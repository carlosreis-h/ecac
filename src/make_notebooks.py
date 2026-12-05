"""Generate notebooks/01_data.ipynb (Sections 1 to 6 of the brief).

The notebook is the report for these sections: the question, the code that
produces the evidence, and the answer under the number of the question. The
answers are kept in `answers_part1.py`, apart from the code, and they quote only
numbers that a cell above them prints.

Run from the project root, then execute the notebook:

    python src/make_notebooks.py
    python -m nbconvert --to notebook --execute --inplace notebooks/01_data.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

from answers_part1 import ANSWERS

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def answer(number: str) -> dict:
    return md(f"### Answer {number}\n\n" + ANSWERS[number].strip("\n"))


def notebook(cells: list[dict]) -> dict:
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:03d}"          # stable ids, required by recent nbformat
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.12"}},
            "nbformat": 4, "nbformat_minor": 5}


SETUP = r"""
import sys
import warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cleaning
from config import (AUDIO_DIR, AV_VALUES_CSV, COVERS_DIR, FIGURES, LYRICS_DIR, QUADRANTS, SEED,
                    TABLES_OUT, TEST_CSV)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 50)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})
COLOURS = {"Q1": "#c0392b", "Q2": "#8e44ad", "Q3": "#2471a3", "Q4": "#239b56"}


def save(fig, name):
    # display() works whatever backend an imported module selected; plt.show() does not.
    from IPython.display import display

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # colour bars and suptitles make tight_layout complain
        fig.tight_layout()
    fig.savefig(FIGURES / name)
    display(fig)
    plt.close(fig)
"""


# The mechanism assigned to each column, read from the evidence table of 4.2.
MECHANISM_CELL = r"""
# Read from the table above. "Structural" = the New collection run never recorded the field.
MECHANISM = {
    "Duration (blank as delivered)": "MAR: on the collection run (18 % Old, 45 % New) and on the quadrant; MNAR not testable",
    "ActualYear (blank as delivered)": "MAR: on the artist's number of songs (27 % for one-song artists, 17 % for 3+)",
    "Relevance": "structural for the New run (100 %); MCAR within the Old run (no association found)",
    "Year": "structural for the New run; within the Old run 5 %, no clear association",
    "LowestYear": "structural for the New run; MAR on the quadrant within the Old run",
    "Genres": "MAR on the target: 7 % missing in Q1, 25 % in Q4",
    "Themes": "MAR on the target: 32 % missing in Q2, 9 % in Q3",
    "Styles": "structural for the New run; almost complete in the Old run",
    "Moods": "structural for the New run; complete in the Old run",
    "AppearancesTrackIDs": "structural for the New run; 4 % in the Old run",
    "Sample": "structural: the New run did not record it",
}
print(pd.Series(MECHANISM, name="mechanism assigned").to_string())
"""


def part1() -> dict:
    cells: list[dict] = []
    add = cells.append

    add(md("""
# ECAC — Part 1: the dataset, understanding, exploration and cleaning

Music emotion recognition on MERGE: one label per song, the quadrant of Russell's
circumplex (valence × arousal, each cut at 0.5).

This notebook answers **Sections 1 to 6** of the brief. Each answer sits under the
number of its question, and every number it quotes is printed by a cell above it.
Exploration is done on the **training songs**; a check that only reads a file
(for example, whether a media file exists) may look at every row.

`truth/` is opened in Section 6 and nowhere before it.
"""))
    add(code(SETUP))

    # ------------------------------------------------------------------ 0
    add(md("""
## 0. The test partition, locked first

`test_songs.csv` lists 409 songs. They are separated before anything else and are
never used to fit an imputer, a scaler, a vocabulary, a selection, a reduction, a
resampling or a hyperparameter.
"""))
    add(code(r"""
raw = cleaning.load_raw()                       # metadata.csv as text; a blank cell is ''
test_ids = set(pd.read_csv(TEST_CSV, dtype=str)["Audio_Song"])

copies = raw[raw.duplicated(keep="first")]      # the extra copy of each exact duplicate
unique, n_removed = cleaning.deduplicate(raw)
songs = cleaning.with_split(unique)
train = songs[songs["split"] == "train"].copy()

print(f"rows in metadata.csv          {len(raw):5d}")
print(f"exact duplicate rows (extra)  {n_removed:5d}   of which on test songs: {int(copies['Audio_Song'].isin(test_ids).sum())}")
print(f"unique songs                  {len(songs):5d}")
print(f"test songs listed             {len(test_ids):5d}   found in the table: {len(test_ids & set(songs['Audio_Song']))}")
print(f"training songs                {len(train):5d}")

assert len(test_ids) == 409 and test_ids <= set(songs["Audio_Song"])
assert set(train["Audio_Song"]).isdisjoint(test_ids)
"""))
    add(answer("0"))

    # ------------------------------------------------------------------ 1
    add(md("""
## 1. The dataset

`merge_ecac/` holds the damaged tables, and all the work is done on them.
`merge_original/` is read for the ceiling of Section 13 and, in 6.2, for the published
duration of ten flagged records; `truth/` only in Section 6.
"""))
    add(code(r"""
manifest = pd.read_csv(TABLES_OUT / "manifest.csv")
print(pd.crosstab(manifest["split"], manifest["quadrant"], margins=True).to_string())
print()
print("songs with each file:")
print(manifest.groupby("split")[["has_audio", "has_lyrics", "has_cover"]].sum().to_string())
"""))
    add(answer("1"))

    # ------------------------------------------------------------------ 2
    add(md("""
## 2. Data understanding

### 2.1 What is each column supposed to contain?

The role of each column comes from `DATA_DICTIONARY.md`. The table also reports
what the file actually holds, on the 1323 unique songs.
"""))
    add(code(r"""
ROLE = {
    "Audio_Song": "identifier", "Lyric_Song": "identifier", "Quadrant": "target",
    "AllMusic Id": "identifier", "AllMusic Extraction Date": "administrative",
    "Artist": "identifier (group)", "Title": "identifier (text)", "Relevance": "administrative (query score)",
    "Year": "measurement (date)", "LowestYear": "measurement (date)", "Duration": "measurement",
    "Moods": "measurement (tags)", "MoodsAll": "measurement (tags)", "MoodsAllWeights": "measurement (weights)",
    "Genres": "measurement (tags)", "GenreWeights": "measurement (weights)",
    "Themes": "measurement (tags)", "ThemeWeights": "measurement (weights)",
    "Styles": "measurement (tags)", "StyleWeights": "measurement (weights)",
    "AppearancesTrackIDs": "identifier (list)", "AppearancesAlbumIDs": "identifier (list)",
    "Sample": "administrative", "SampleURL": "administrative", "ActualYear": "measurement (date)",
    "num_Genres": "measurement (count)", "num_MoodsAll": "measurement (count)",
}
columns = [c for c in raw.columns]
inventory = pd.DataFrame({
    "column": columns,
    "role": [ROLE[c] for c in columns],
    "missing_%": [100 * (songs[c] == "").mean() for c in columns],
    "n_unique": [songs.loc[songs[c] != "", c].nunique() for c in columns],
    "example": [songs.loc[songs[c] != "", c].iloc[0][:40] for c in columns],
})
print(inventory.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
print()
print("roles:", inventory["role"].str.split(" ").str[0].value_counts().to_dict())
"""))
    add(code(r"""
filled = songs.loc[songs["AppearancesTrackIDs"] != ""]
own = [a in t.split(",") for a, t in zip(filled["Audio_Song"], filled["AppearancesTrackIDs"])]
print(f"AppearancesTrackIDs holds the song's own id: {sum(own)} of {len(filled)} non-empty rows")
print(f"num_Genres filled on {int((songs['num_Genres'] != '').sum())} rows, num_MoodsAll on {int((songs['num_MoodsAll'] != '').sum())}")
print()
print("Sample against the collection run (all songs):")
print(pd.crosstab(songs["AllMusic Extraction Date"], songs["Sample"].replace("", "(blank)")).to_string())
"""))
    add(answer("2.1"))

    add(md("""
### 2.2 Do the four sources join one to one?

The four sources are `metadata.csv`, `av_values.csv`, `test_songs.csv` and the media folders.
"""))
    add(code(r"""
av = pd.read_csv(AV_VALUES_CSV, dtype={"Audio_Song": str, "Lyric_Song": str})
joined = songs.merge(av, on=["Audio_Song", "Lyric_Song"], how="outer", indicator=True)
print("metadata (unique songs) x av_values:", joined["_merge"].value_counts().to_dict())

different_ids = songs[songs["Audio_Song"] != songs["Lyric_Song"]]
print(f"rows whose Audio_Song differs from Lyric_Song: {len(different_ids)}, e.g.",
      different_ids[["Audio_Song", "Lyric_Song"]].head(2).values.tolist())

recomputed = np.where(joined["Arousal"] >= 0.5, np.where(joined["Valence"] >= 0.5, "Q1", "Q2"),
                      np.where(joined["Valence"] >= 0.5, "Q4", "Q3"))
print(f"quadrant recomputed from Arousal/Valence equals Quadrant on {(recomputed == joined['Quadrant']).sum()} of {len(joined)}")

files = {name: {p.stem for p in folder.rglob(f"*{suffix}")}
         for name, folder, suffix in (("audio", AUDIO_DIR, ".mp3"), ("lyrics", LYRICS_DIR, ".txt"),
                                      ("covers", COVERS_DIR, ".jpg"))}
keys = {"audio": songs["Audio_Song"], "lyrics": songs["Lyric_Song"], "covers": songs["Audio_Song"]}
for name in files:
    rows_with_file = keys[name].isin(files[name]).sum()
    print(f"{name:7s} files on disk {len(files[name]):5d}   table rows with a file {rows_with_file:5d}   "
          f"files with no row {len(files[name] - set(keys[name])):5d}")
"""))
    add(answer("2.2"))

    add(md("""
### 2.3 From the documentation alone: which columns may give the target away?

The list is in `docs/LEAKAGE_SUSPECTS.md`. It was written from the data dictionary and
the brief before any association with the target was computed. The git history
records the order: the list was committed before the script that measures the
associations.
"""))
    add(code(r"""
import subprocess

def first_commit(path):
    try:
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT,
                                capture_output=True, text=True, timeout=20).stdout.strip()
        if inside != "true":
            return "no git history in this copy of the project"
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ci %h", "--", path],
                             cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return out[-1] if out else "not committed"
    except Exception as error:
        return f"git unavailable ({error.__class__.__name__})"

print(f"docs/LEAKAGE_SUSPECTS.md first committed : {first_commit('docs/LEAKAGE_SUSPECTS.md')}")
print(f"src/run_predictive_power.py first committed: {first_commit('src/run_predictive_power.py')}")

SUSPECTS = {
    "the target": ["Quadrant", "Arousal", "Valence"],
    "AllMusic mood tags (the labels were mapped from them)": ["Moods", "MoodsAll", "MoodsAllWeights", "num_MoodsAll"],
    "other AllMusic taxonomies": ["Genres", "GenreWeights", "Themes", "ThemeWeights", "Styles", "StyleWeights", "num_Genres"],
    "group key": ["Artist"],
    "identifiers": ["Audio_Song", "Lyric_Song", "AllMusic Id", "Title", "AppearancesTrackIDs", "AppearancesAlbumIDs", "SampleURL"],
    "administrative": ["AllMusic Extraction Date", "Sample", "Relevance"],
}
for group, names in SUSPECTS.items():
    print(f"{len(names):2d}  {group}: {', '.join(names)}")
suspected_columns = {c for names in SUSPECTS.values() for c in names}
print(f"\n{len(suspected_columns)} names on the list; {len(suspected_columns & set(raw.columns))} of them are columns of metadata.csv")
"""))
    add(answer("2.3"))

    # ------------------------------------------------------------------ 3
    add(md("""
## 3. Exploratory analysis

On the 914 training songs. The dates are parsed with the explicit formats of
`cleaning.parse_year`; nothing else is changed yet, so the values below are the
values as delivered.

### 3.1 Describe every column
"""))
    add(code(r"""
numeric = pd.DataFrame({
    "Duration": cleaning._number(train["Duration"]),
    "Relevance": cleaning._number(train["Relevance"]),
    "Year": train["Year"].map(cleaning.parse_year),
    "LowestYear": train["LowestYear"].map(cleaning.parse_year),
    "ActualYear": cleaning._number(train["ActualYear"]),
    "Sample": cleaning._number(train["Sample"]),
    "num_Genres": cleaning._number(train["num_Genres"]),
    "num_MoodsAll": cleaning._number(train["num_MoodsAll"]),
})
mad = lambda s: (s - s.median()).abs().median()
describe = pd.DataFrame({
    "n": numeric.count(), "missing_%": 100 * numeric.isna().mean(),
    "mean": numeric.mean(), "median": numeric.median(), "sd": numeric.std(),
    "MAD": numeric.apply(mad), "min": numeric.min(), "max": numeric.max(), "skew": numeric.skew(),
})
print("numeric columns, as delivered (training songs):")
print(describe.to_string(float_format=lambda v: f"{v:,.3f}"))

text_columns = [c for c in raw.columns if c not in numeric.columns]
text = pd.DataFrame({
    "missing_%": [100 * (train[c] == "").mean() for c in text_columns],
    "n_unique": [train.loc[train[c] != "", c].nunique() for c in text_columns],
    "top_share_%": [100 * train.loc[train[c] != "", c].value_counts(normalize=True).iloc[0] for c in text_columns],
}, index=text_columns)
print("\ntext columns (training songs):")
print(text.to_string(float_format=lambda v: f"{v:.1f}"))
"""))
    add(code(r"""
missing_by_class = pd.DataFrame({c: (train[c] == "").groupby(train["Quadrant"]).mean() * 100
                                 for c in raw.columns if (train[c] == "").any()}).T
print("missing rate (%) by quadrant, training songs")
print(missing_by_class.round(1).to_string())
"""))
    add(code(r"""
fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
for ax, column in zip(axes.ravel(), numeric.columns):
    values = numeric[column].dropna()
    if column == "Duration":
        values = np.log10(values[values > 0])
        ax.set_xlabel("log10(Duration), positive values only")
    else:
        ax.set_xlabel(column)
    ax.hist(values, bins=40, color="#555")
    ax.set_title(f"{column}  (n = {len(values)})")
save(fig, "s3_histograms.png")
"""))
    add(code(r"""
order_cols = missing_by_class.index.tolist()
pattern = (train[order_cols] == "").astype(int)
pattern = pattern[pattern.mean().sort_values(ascending=False).index]
rows = pattern.sort_values(list(pattern.columns), ascending=False)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.imshow(rows.T.values, aspect="auto", cmap="Greys", interpolation="nearest")
ax.set_yticks(range(len(rows.columns)), rows.columns)
ax.set_xlabel("training songs, sorted by their pattern of missing cells (black = missing)")
ax.set_title("Map of missing values")
save(fig, "s3_missing_map.png")
"""))
    add(code(r"""
pairs = numeric[["Duration", "Relevance", "Year", "LowestYear", "ActualYear"]].copy()
pairs["Duration"] = np.log10(pairs["Duration"].where(pairs["Duration"] > 0))
pairs.columns = ["log10 Duration", "Relevance", "Year", "LowestYear", "ActualYear"]
colours = train["Quadrant"].map(COLOURS).to_numpy()
names = list(pairs.columns)
fig, axes = plt.subplots(len(names), len(names), figsize=(11, 11))
for i, y_name in enumerate(names):
    for j, x_name in enumerate(names):
        ax = axes[i, j]
        if i == j:
            ax.hist(pairs[x_name].dropna(), bins=30, color="#555")
        else:
            both = pairs[[x_name, y_name]].notna().all(axis=1).to_numpy()   # each pair uses the songs that have both
            ax.scatter(pairs.loc[both, x_name], pairs.loc[both, y_name], c=colours[both], s=4, alpha=0.5)
        ax.set_xlabel(x_name if i == len(names) - 1 else "")
        ax.set_ylabel(y_name if j == 0 else "")
        ax.tick_params(labelsize=6)
fig.suptitle("Pairwise scatter, training songs as delivered, coloured by quadrant (Q1 red, Q2 purple, Q3 blue, Q4 green)")
save(fig, "s3_scatter_matrix.png")
"""))
    add(answer("3.1"))

    add(md("### 3.2 Nearly empty, constant, or measuring something other than its name"))
    add(code(r"""
summary = text.copy()
for column in numeric.columns:
    present = numeric[column].dropna()
    summary.loc[column] = [100 * numeric[column].isna().mean(), present.nunique(),
                           100 * present.value_counts(normalize=True).iloc[0] if len(present) else np.nan]
print("nearly empty (more than 90 % missing):")
print(summary[summary["missing_%"] > 90].to_string(float_format=lambda v: f"{v:.1f}"))
print("\nconstant or almost constant (one value on more than 95 % of the filled rows):")
print(summary[summary["top_share_%"] > 95].to_string(float_format=lambda v: f"{v:.1f}"))
"""))
    add(code(r"""
duration = numeric["Duration"]
print("Duration, as delivered (training songs):")
print(f"  <= 0                  {int((duration <= 0).sum())}   (0: {int((duration == 0).sum())}, -1: {int((duration == -1).sum())})")
print(f"  exactly 9999          {int((duration == 9999).sum())}")
print(f"  between 0 and 30      {int(((duration > 0) & (duration < 30)).sum())}   e.g. {sorted(duration[(duration > 0) & (duration < 30)].round(2).tolist())[:5]}")
print(f"  between 30 and 10000  {int(((duration >= 30) & (duration <= 10000) & (duration != 9999)).sum())}   max {duration[(duration >= 30) & (duration < 9999)].max():.0f}")
print(f"  above 10000 (not 9999) {int(((duration > 10000)).sum())}   min {duration[duration > 10000].min():.0f}, max {duration[duration > 10000].max():.0f}")
relevance = numeric["Relevance"].dropna()
print(f"\nRelevance: median {relevance.median():.4f}, IQR {relevance.quantile(.25):.4f}-{relevance.quantile(.75):.4f}, "
      f"share between 1.0 and 1.1: {((relevance >= 1) & (relevance < 1.1)).mean():.1%}, max {relevance.max():.4f}")
actual_text = train["ActualYear"]
print("\nActualYear values that are not a year between 1940 and 2026:",
      actual_text[(actual_text != "") & ~actual_text.str.fullmatch(r"(19[4-9]\d|20[0-2]\d)")].value_counts().to_dict())
for column in ["Year", "LowestYear"]:
    shapes = train[column].str.replace(r"\d", "9", regex=True).replace("", "(blank)").value_counts()
    print(f"{column} written as:", shapes.to_dict())
"""))
    add(answer("3.2"))

    add(md("""
### 3.3 How well does each column alone predict the quadrant?

Each column is used **alone** to predict the quadrant, with a small model fitted
inside 5-fold stratified cross-validation on the training songs
(`src/run_predictive_power.py`): kNN on a numeric column (for `Year` and
`LowestYear`, on the year the date names), a logistic regression on the one-hot or
multi-hot encoding of a categorical or tag column, and, for `Artist`, the majority
quadrant of the artist's other songs.
"""))
    add(code(r"""
import run_predictive_power

run_predictive_power.main()
power = pd.read_csv(TABLES_OUT / "column_predictive_power.csv").sort_values("f1_macro", ascending=False)
print(power[["column", "role", "missing_%", "f1_macro", "accuracy"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(power["column"], power["f1_macro"], color=["#c0392b" if v > 0.3 else "#888" for v in power["f1_macro"]])
ax.axvline(0.143, color="black", linestyle="--", linewidth=1, label="always Q1 (0.143)")
ax.invert_yaxis()
ax.set_xlabel("macro F1 of the column alone, 5-fold CV on the training songs")
from matplotlib.patches import Patch
ax.legend(handles=[*ax.get_legend_handles_labels()[0], Patch(color="#c0392b", label="above 0.30 alone (3.4)")],
          loc="lower right")
save(fig, "s3_predictive_power.png")
"""))
    add(code(r"""
keys = train["Artist"].map(cleaning.canonical_artist)
per_artist = train.groupby(keys)["Quadrant"].agg(["size", "nunique"])
multi = per_artist[per_artist["size"] > 1]
print(f"training artists with more than one song: {len(multi)}; "
      f"with all their songs in one quadrant: {int((multi['nunique'] == 1).sum())} ({(multi['nunique'] == 1).mean():.1%})")
print("median Relevance by quadrant:", numeric["Relevance"].groupby(train["Quadrant"]).median().round(3).to_dict())
"""))
    add(answer("3.3"))

    add(md("### 3.4 Compare 3.3 with the list of 2.3"))
    add(code(r"""
power["on_the_2_3_list"] = power["column"].isin(suspected_columns)
strong = power[power["f1_macro"] > 0.30]
print("columns whose macro F1 alone is above 0.30:")
print(strong[["column", "f1_macro", "on_the_2_3_list"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\n{int(strong['on_the_2_3_list'].sum())} of {len(strong)} were on the list written from the documentation")
weak_but_listed = power[(power["f1_macro"] <= 0.30) & power["on_the_2_3_list"]]["column"].tolist()
print(f"on the list but not strong alone ({len(weak_but_listed)}):", weak_but_listed)
"""))
    add(answer("3.4"))

    add(md("### 3.5 Songs per artist, and test songs that share an artist with the rest"))
    add(code(r"""
all_keys = songs["Artist"].map(cleaning.canonical_artist)
per_key = songs.groupby(all_keys).agg(songs=("Audio_Song", "size"), spellings=("Artist", "nunique"),
                                      name=("Artist", "first"))
print(f"canonical artists {len(per_key)}; raw spellings {songs['Artist'].nunique()}; "
      f"keys written in more than one way {int((per_key['spellings'] > 1).sum())}")
print("songs per artist:", per_key["songs"].describe()[["mean", "50%", "max"]].round(2).to_dict(),
      f"artists with more than one song: {int((per_key['songs'] > 1).sum())}")
print("largest artists:", per_key.sort_values("songs", ascending=False).head(5)[["name", "songs"]].values.tolist())
variants = songs.assign(key=all_keys).groupby("key")["Artist"].unique()
print("examples of spellings of one artist:", [list(v) for v in variants[variants.map(len) > 1].head(4)])

train_keys = set(all_keys[songs["split"] == "train"])
test_rows = songs[songs["split"] == "test"]
test_keys = test_rows["Artist"].map(cleaning.canonical_artist)
shared = test_keys.isin(train_keys)
print(f"\ntest songs whose artist also has training songs: {int(shared.sum())} of {len(test_rows)} ({shared.mean():.1%})")

# What knowing the artist is worth, measured on the training songs only (no prediction is scored on the test labels before 14):
# each training song whose artist has other training songs, answered by their most frequent quadrant.
right = []
for _, quadrants in train.groupby(train["Artist"].map(cleaning.canonical_artist))["Quadrant"]:
    for position in range(len(quadrants) if len(quadrants) > 1 else 0):
        others = quadrants.drop(quadrants.index[position])
        right.append(others.value_counts().idxmax() == quadrants.iloc[position])
print(f"training songs whose artist has other training songs: {len(right)}; the most frequent quadrant "
      f"of those other songs is right for {np.mean(right):.1%} of them")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(per_key["songs"], bins=range(1, int(per_key["songs"].max()) + 2), color="#555", align="left")
ax.set_yscale("log")
ax.set_xlabel("songs per canonical artist (all 1323 songs)")
ax.set_ylabel("artists (log scale)")
save(fig, "s3_artist_counts.png")
"""))
    add(answer("3.5"))

    # ------------------------------------------------------------------ 4.1
    add(md("""
## 4. Cleaning

The detectors live in `src/cleaning.py`: Section 4 applies them, and Section 6
scores the same flags against `truth/`.

### 4.1 Duplicates
"""))
    add(code(r"""
result = cleaning.run()
clean = result["clean"]
groups = result["groups"]
exclusions = result["exclusions"]

print(f"4.1.1 identical rows: {n_removed} extra copies removed, "
      f"{int(copies['Audio_Song'].isin(test_ids).sum())} of them copies of test songs")
dup_ids = copies["Audio_Song"]
print("      the copies are identical in every column:", bool((raw[raw["Audio_Song"].isin(dup_ids)]
      .groupby("Audio_Song").nunique() <= 1).all().all()))
"""))
    add(code(r"""
import re

def normalised_title(title):
    title = re.sub(r"\s*[\(\[].*?[\)\]]", "", title.lower())
    title = re.split(r"\s+-\s+", title)[0]
    return re.sub(r"[^a-z0-9]", "", title)

songs_key = songs.assign(artist_key=all_keys, title_key=songs["Title"].map(normalised_title))
by_name = songs_key[songs_key.duplicated(["artist_key", "title_key"], keep=False)]
print("4.1.2 evidence, on the 1323 unique songs")
print(f"  identifiers   : {songs['Audio_Song'].duplicated().sum()} repeated Audio_Song after removing exact copies")
print(f"  artist + title: {by_name.groupby(['artist_key', 'title_key']).ngroups} groups")
print(by_name.sort_values(["artist_key", "title_key"])[["Audio_Song", "split", "Artist", "Title", "Quadrant"]].to_string(index=False))
print()
print("  same audio file or same lyric file:")
print(groups.to_string(index=False))

audio_groups = groups[groups["evidence"] == "audio"].groupby("group")["song_id"].apply(set)
lyric_groups = groups[groups["evidence"] == "lyrics"].groupby("group")["song_id"].apply(set)
name_groups = by_name.groupby(["artist_key", "title_key"])["Audio_Song"].apply(set)
print("\n  do the kinds of evidence agree?")
for label, found in (("audio", audio_groups), ("lyrics", lyric_groups), ("artist+title", name_groups)):
    for members in found:
        others = [name for name, other in (("audio", audio_groups), ("lyrics", lyric_groups), ("artist+title", name_groups))
                  if name != label and any(members <= o for o in other)]
        print(f"    {label:12s} {sorted(members)} also found by: {others or 'nothing else'}")
"""))
    add(code(r"""
cover_hash = songs["Audio_Song"].map(lambda s: cleaning.file_hash(cleaning.media_path(COVERS_DIR, s, ".jpg")))
cover_groups = songs.assign(h=cover_hash)[cover_hash != ""].groupby("h")
sizes = cover_groups.size()
crossing = cover_groups["split"].nunique()
print(f"identical cover files: {int((sizes > 1).sum())} groups, {int(sizes[sizes > 1].sum())} songs; "
      f"{int((crossing > 1).sum())} groups have songs on both sides of the test boundary")
same_artist = cover_groups.apply(lambda g: g["Artist"].map(cleaning.canonical_artist).nunique() == 1)
print(f"groups whose songs all share one artist: {int(same_artist[sizes > 1].sum())} of {int((sizes > 1).sum())}")
print()
print("training songs that leave the fitting set:")
print(exclusions.to_string(index=False))
"""))
    add(answer("4.1"))

    # ------------------------------------------------------------------ 4.2
    add(md("""
### 4.2 Missing values

The mechanism is read from the data: is the missing indicator of a column
associated with the target, with another observed column, or with a proxy of its
own value? The proxy used for `Duration` is the length of the lyric, a property of
the same song that tracks its duration.
"""))
    add(code(r"""
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

lyric_block = pd.read_csv(ROOT / "features" / "engineered_lyrics.csv").set_index("song_id")
tr = clean[clean["split"] == "train"].set_index("Audio_Song")
tr["artist_songs"] = tr["artist_key"].map(tr["artist_key"].value_counts())
tr["lyric_words"] = lyric_block.reindex(tr.index)["n_words"]

observed_duration = tr["duration_sec"].notna()
rho, p_rho = spearmanr(tr.loc[observed_duration, "duration_sec"], tr.loc[observed_duration, "lyric_words"], nan_policy="omit")
print(f"proxy check: Spearman(duration, lyric words) on songs with both = {rho:.2f} (p = {p_rho:.1e})")

old_run = tr["AllMusic Extraction Date"] == "Old"


def evidence(column, missing):
    table = pd.crosstab(missing, tr["Quadrant"])
    p_class = chi2_contingency(table)[1] if table.shape[0] == 2 else np.nan
    old_table = pd.crosstab(missing[old_run], tr.loc[old_run, "Quadrant"])
    p_class_old = chi2_contingency(old_table)[1] if old_table.shape[0] == 2 else np.nan
    rate = missing.groupby(tr["Quadrant"]).mean()
    single = missing[tr["artist_songs"] == 1].mean()
    several = missing[tr["artist_songs"] >= 3].mean()
    p_artist = mannwhitneyu(tr.loc[missing, "artist_songs"], tr.loc[~missing, "artist_songs"]).pvalue if 0 < missing.sum() < len(missing) else np.nan
    words_missing = tr.loc[missing, "lyric_words"].median()
    words_present = tr.loc[~missing, "lyric_words"].median()
    p_words = mannwhitneyu(tr.loc[missing, "lyric_words"].dropna(), tr.loc[~missing, "lyric_words"].dropna()).pvalue if 0 < missing.sum() < len(missing) else np.nan
    new_run = missing[~old_run].mean()
    old_run_rate = missing[old_run].mean()
    return {"column": column, "missing_%": 100 * missing.mean(),
            "Old / New run %": f"{100 * old_run_rate:.0f} / {100 * new_run:.0f}",
            "by quadrant Q1/Q2/Q3/Q4 %": "/".join(f"{100 * v:.0f}" for v in rate.reindex(QUADRANTS)), "p quadrant": p_class,
            "p quadrant, Old run": p_class_old,
            "1-song / 3+-song artists %": f"{100 * single:.0f} / {100 * several:.0f}", "p artist size": p_artist,
            "lyric words missing / present": f"{words_missing:.0f} / {words_present:.0f}", "p lyric words": p_words}

print(f"training songs from the Old run: {int(old_run.sum())}, from the New run: {int((~old_run).sum())}")
checks = {
    "Duration (blank as delivered)": tr["Duration"] == "",
    "Duration (after the rules)": tr["duration_sec"].isna(),
    "ActualYear (blank as delivered)": tr["ActualYear"] == "",
    "ActualYear (after the rules)": tr["actual_year"].isna(),
    "Relevance": tr["relevance"].isna(),
    "Year": tr["year"].isna(),
    "LowestYear": tr["lowest_year"].isna(),
    "Genres": tr["Genres"] == "",
    "Themes": tr["Themes"] == "",
    "Styles": tr["Styles"] == "",
    "Moods": tr["Moods"] == "",
    "AppearancesTrackIDs": tr["AppearancesTrackIDs"] == "",
    "Sample": tr["Sample"] == "",
}
mechanism_evidence = pd.DataFrame([evidence(name, mask) for name, mask in checks.items()])
print(mechanism_evidence.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
"""))
    add(code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for ax, (title, mask) in zip(axes, (("Duration blank as delivered", tr["Duration"] == ""),
                                    ("ActualYear blank as delivered", tr["ActualYear"] == ""),
                                    ("Genres blank", tr["Genres"] == ""))):
    rate = mask.groupby([tr["AllMusic Extraction Date"], tr["Quadrant"]]).mean().unstack().reindex(columns=QUADRANTS)
    for offset, run in zip((-0.2, 0.2), ("Old", "New")):
        if run in rate.index:
            ax.bar(np.arange(4) + offset, 100 * rate.loc[run], 0.4, label=f"{run} run",
                   color="#555" if run == "Old" else "#c0392b")
    ax.set_xticks(range(4), QUADRANTS)
    ax.set_ylabel("% missing")
    ax.set_title(title)
axes[0].legend()
fig.suptitle("Missing rate by quadrant and collection run, training songs")
save(fig, "s4_missing_mechanisms.png")
"""))
    add(code(MECHANISM_CELL))
    add(answer("4.2"))

    # ------------------------------------------------------------------ 4.3
    add(md("""
### 4.3 Errors: a value that cannot be true, found by a rule

The rules come from the data dictionary, each one quoted in its `reason`. No
statistic is involved.
"""))
    add(code(r"""
rules = result["rules"]
print(rules[["rule", "columns", "caught_train", "caught_test", "action"]].to_string(index=False))
print()
masks = cleaning.rule_masks(songs)
for name in ["duration_in_minutes", "duration_in_milliseconds", "actual_year_sentinel", "actual_year_future",
             "actual_year_before_lowest", "artist_spelling_variant"]:
    rows = songs[masks[name] & (songs["split"] == "train")].head(2)
    shown = {"duration_in_minutes": ["Duration"], "duration_in_milliseconds": ["Duration"],
             "actual_year_sentinel": ["ActualYear"], "actual_year_future": ["ActualYear"],
             "actual_year_before_lowest": ["ActualYear", "LowestYear"], "artist_spelling_variant": ["Artist"]}[name]
    print(f"{name}: " + "; ".join(str(r) for r in rows[shown].to_dict("records")))

train_songs = songs[songs["split"] == "train"]
for tags, weights in (("MoodsAll", "MoodsAllWeights"), ("Genres", "GenreWeights"), ("Themes", "ThemeWeights"), ("Styles", "StyleWeights")):
    n_tags = train_songs[tags].map(lambda v: len(cleaning._split_list(v)))
    n_weights = train_songs[weights].map(lambda v: len(cleaning._split_list(v)))
    bad = (n_tags > 0) & (n_weights > 0) & (n_tags != n_weights)
    example = train_songs[bad].head(1)
    shown = f"e.g. {int(n_tags[bad].iloc[0])} tags, {int(n_weights[bad].iloc[0])} weights" if bad.any() else ""
    print(f"weights_count_mismatch on {tags}/{weights}: {int(bad.sum())} training songs {shown}")
"""))
    add(code(r"""
pair = clean[(clean["split"] == "train") & (clean["year_before_lowest"] == 1)]
years = clean.loc[clean["split"] == "train", ["actual_year", "lowest_year"]]
lo, hi = years.quantile(0.01), years.quantile(0.99)
inside = pair["actual_year"].between(lo["actual_year"], hi["actual_year"]) & pair["lowest_year"].between(lo["lowest_year"], hi["lowest_year"])
print(f"pairs with ActualYear < LowestYear (training): {len(pair)}; both values inside their column's 1-99 % range: {int(inside.sum())}")
print(pair[["Artist", "Title", "actual_year", "lowest_year"]].head(5).to_string(index=False))
"""))
    add(code(r"""
# A name cannot contain the replacement character: an accented letter written as "ï¿½".
BROKEN = "ï¿½"
where = songs.apply(lambda row: [c for c in songs.columns if BROKEN in str(row[c])], axis=1)
broken = songs.loc[where.map(len) > 0]
print(f"rows with a broken character: {int((broken['split'] == 'train').sum())} training songs, "
      f"{int((broken['split'] == 'test').sum())} test songs; columns: {where[where.map(len) > 0].explode().value_counts().to_dict()}")
artists = clean.loc[clean["Audio_Song"].isin(broken["Audio_Song"]) & clean["Artist"].astype(str).str.contains(BROKEN, regex=False)]
print("artist as written -> canonical key of 4.1.5:")
print(artists[["Artist", "artist_key"]].drop_duplicates().to_string(index=False))
same_key = clean[clean["artist_key"].isin(artists["artist_key"])]
spellings = same_key.groupby("artist_key")["Artist"].unique()
print(f"keys with one spelling: {int((spellings.map(len) == 1).sum())}; with more than one:",
      {key: list(names) for key, names in spellings[spellings.map(len) > 1].items()})
"""))
    add(answer("4.3"))

    # ------------------------------------------------------------------ 4.4
    add(md("""
### 4.4 Outliers: a value that is unusual, and may be true

On the values left after the rules of 4.3, training songs only. Centres, spreads
and thresholds are estimated on the training songs.

#### 4.4.1 Univariate: z-score, modified z-score (MAD), Tukey's fences
"""))
    add(code(r"""
trn = clean["split"] == "train"
univariate = {}
for column in cleaning.NUMERIC:
    scores = cleaning.univariate_scores(clean, trn, column)[trn]
    univariate[column] = {name: rule(scores).fillna(False) for name, rule in cleaning.UNIVARIATE.items()}
counts = pd.DataFrame({column: {name: int(mask.sum()) for name, mask in flags.items()}
                       for column, flags in univariate.items()}).T
counts.insert(0, "n", clean.loc[trn, cleaning.NUMERIC].notna().sum())
counts["skew"] = clean.loc[trn, cleaning.NUMERIC].skew().round(2)
print(counts.to_string())
for column in cleaning.NUMERIC:
    f = univariate[column]
    only_tukey = f["Tukey 1.5 IQR"] & ~f["modified z > 3.5"] & ~f["z > 3"]
    print(f"{column:12s} flagged by all three: {int((f['z > 3'] & f['modified z > 3.5'] & f['Tukey 1.5 IQR']).sum()):3d}   "
          f"by Tukey only: {int(only_tukey.sum()):3d}")
"""))
    add(code(r"""
fig, axes = plt.subplots(1, 5, figsize=(14, 4))
markers = {"z > 3": ("o", "#c0392b", 0.18), "modified z > 3.5": ("s", "#2471a3", 0.0), "Tukey 1.5 IQR": ("^", "#239b56", -0.18)}
for ax, column in zip(axes, cleaning.NUMERIC):
    values = clean.loc[trn, column]
    ax.boxplot(values.dropna(), whis=1.5, widths=0.3)
    for name, (marker, colour, offset) in markers.items():
        hit = values[univariate[column][name]]
        ax.scatter(np.full(len(hit), 1 + offset), hit, marker=marker, s=14, color=colour, label=name, alpha=0.7)
    ax.set_title(column)
    ax.set_xticks([])
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Box plots with Tukey's fences (1.5 IQR); the values flagged by each criterion beside them")
save(fig, "s4_boxplots.png")
"""))
    add(md("#### 4.4.2 Multivariate: k-means and DBSCAN on the same numeric space"))
    add(code(r"""
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

space = cleaning.multivariate_space(clean, trn)        # training songs, robust-scaled, missing kept missing
too_sparse = space.notna().sum(axis=1) < 2             # a joint position needs at least two coordinates
print(f"training songs with fewer than two of the five values, left out of the joint space: {int(too_sparse.sum())}")
space = space[~too_sparse]
D = cleaning.pairwise_distances(space)                 # distance on the coordinates two songs share
X = space.fillna(0.0).to_numpy()                       # k-means needs complete points: missing at the median (0)
print(f"space: {X.shape[0]} training songs x {X.shape[1]} columns {list(space.columns)}, robust-scaled")
print(f"songs with every coordinate: {int(space.notna().all(axis=1).sum())}; DBSCAN and the kNN distance use "
      f"the coordinates two songs share, k-means uses the median for a missing one")

ks = range(2, 11)
inertia, silhouette = [], []
for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    inertia.append(model.inertia_)
    silhouette.append(silhouette_score(X, model.labels_))
best_k = list(ks)[int(np.argmax(silhouette))]

min_samples = 2 * X.shape[1]                                 # 2 x dimension, the usual starting point
kth = np.sort(np.sort(D, axis=1)[:, min_samples - 1])           # distance to the (min_samples-1)-th other song
line = np.linspace(kth[0], kth[-1], len(kth))
knee = int(np.argmax(line - kth))                            # furthest point below the chord: the knee
eps = float(kth[knee])

fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
axes[0].plot(list(ks), inertia, "o-", color="#555")
axes[0].set_xlabel("k"); axes[0].set_ylabel("inertia"); axes[0].set_title("k-means: elbow")
axes[1].plot(list(ks), silhouette, "o-", color="#555")
axes[1].axvline(best_k, color="#c0392b", linestyle="--"); axes[1].set_xlabel("k"); axes[1].set_title(f"k-means: silhouette (best k = {best_k})")
axes[2].plot(kth, color="#555"); axes[2].axhline(eps, color="#c0392b", linestyle="--")
axes[2].set_xlabel("songs, sorted"); axes[2].set_ylabel(f"distance to the {min_samples - 1}th other song")
axes[2].set_title(f"DBSCAN: k-distance, knee at eps = {eps:.2f}")
save(fig, "s4_parameter_curves.png")
print("silhouette by k:", {int(k): round(float(s), 3) for k, s in zip(ks, silhouette)})
print(f"chosen: k-means k = {best_k};  DBSCAN eps = {eps:.3f}, min_samples = {min_samples}")
"""))
    add(code(r"""
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X)
centroid_distance = np.min(kmeans.transform(X), axis=1)
q1, q3 = np.percentile(centroid_distance, [25, 75])
kmeans_flag = centroid_distance > q3 + 3 * (q3 - q1)         # Tukey's far fence on the distance to the centroid
cluster_sizes = pd.Series(kmeans.labels_).value_counts().sort_index()

dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit(D)
dbscan_flag = dbscan.labels_ == -1
db_sizes = pd.Series(dbscan.labels_[dbscan.labels_ >= 0]).value_counts().sort_index()

print(f"k-means: cluster sizes {cluster_sizes.tolist()}; flagged (distance to centroid beyond Q3 + 3 IQR): {int(kmeans_flag.sum())}")
print(f"DBSCAN : cluster sizes {db_sizes.tolist()}; noise points: {int(dbscan_flag.sum())}")
print(f"flagged by both: {int((kmeans_flag & dbscan_flag).sum())}; k-means only: {int((kmeans_flag & ~dbscan_flag).sum())}; "
      f"DBSCAN only: {int((~kmeans_flag & dbscan_flag).sum())}")

projection = PCA(n_components=2, random_state=SEED).fit(X)
P = projection.transform(X)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
for ax, labels, flag, title in ((axes[0], kmeans.labels_, kmeans_flag, f"k-means, k = {best_k}"),
                                (axes[1], dbscan.labels_, dbscan_flag, f"DBSCAN, eps = {eps:.2f}")):
    ax.scatter(P[~flag, 0], P[~flag, 1], c=labels[~flag], cmap="tab10", s=8, alpha=0.6)
    ax.scatter(P[flag, 0], P[flag, 1], facecolors="none", edgecolors="black", s=40, label="flagged")
    ax.set_title(title); ax.legend(loc="upper right")
    ax.set_xlabel(f"PC1 ({projection.explained_variance_ratio_[0]:.0%})")
axes[0].set_ylabel(f"PC2 ({projection.explained_variance_ratio_[1]:.0%})")
save(fig, "s4_kmeans_dbscan.png")
"""))
    add(code(r"""
# 4.4.3: every group apart from the main one, and the isolated points
def describe_members(mask, label):
    members = space.index[mask]
    block = clean.loc[members, cleaning.NUMERIC]
    print(f"  {label}: {len(members)} songs; "
          + ", ".join(f"{c} {block[c].min():.4g}-{block[c].max():.4g}" for c in ["relevance", "year", "duration_sec"]))
    return members

main_db = db_sizes.idxmax()
print("DBSCAN, every cluster but the largest, and the noise:")
for label in db_sizes.index.drop(main_db):
    describe_members(dbscan.labels_ == label, f"cluster {label}")
noise_members = describe_members(dbscan_flag, "noise")
print(clean.loc[noise_members, ["Artist", "Title", "Quadrant"] + cleaning.NUMERIC].to_string(index=False))
main_km = cluster_sizes.idxmax()
print("\nk-means, every cluster but the largest:")
for label in cluster_sizes.index.drop(main_km):
    describe_members(kmeans.labels_ == label, f"cluster {label}")
print("k-means flagged points:")
print(clean.loc[space.index[kmeans_flag], ["Artist", "Title", "Quadrant"] + cleaning.NUMERIC].to_string(index=False))
whole = clean.loc[trn, "relevance"]
print(f"\nrelevance between 1.45 and 1.51 on {int(whole.between(1.45, 1.51).sum())} training songs; "
      f"between 1.1 and 1.45 on {int(whole.between(1.1, 1.45, inclusive='neither').sum())}")
# Why DBSCAN keeps that group in its main cluster: the songs within eps of a member, outside the group.
in_group = clean.loc[space.index, "relevance"].between(1.45, 1.51).to_numpy()
bridge = (D[in_group][:, ~in_group] <= eps).any(axis=0)
print(f"songs outside the group within eps of one of its members: {int(bridge.sum())}, of which with no relevance: "
      f"{int(clean.loc[space.index[~in_group][bridge], 'relevance'].isna().sum())}")
"""))
    add(code(r"""
# 4.4.4: isolated in the joint space, yet unremarkable column by column and breaking no rule.
# "Unremarkable in every column" = |z| <= 3 and inside Tukey's fences in each of the five columns.
rule_hit = pd.concat([m for name, m in masks.items() if name in
                      ("duration_not_positive", "duration_sentinel_9999", "duration_in_minutes", "duration_in_milliseconds",
                       "actual_year_sentinel", "actual_year_future", "actual_year_before_lowest")], axis=1).any(axis=1)
by_criterion = {name: pd.concat([univariate[c][name] for c in cleaning.NUMERIC], axis=1).any(axis=1)
                for name in cleaning.UNIVARIATE}
unremarkable = ~by_criterion["z > 3"] & ~by_criterion["Tukey 1.5 IQR"] & ~rule_hit.reindex(space.index)

# Isolation: distance to the 5th nearest neighbour. "Isolated" uses the same cut as the k-means
# flag of 4.4.2: Tukey's far fence, Q3 + 3 IQR, on the distribution of that distance.
isolation = cleaning.knn_distance(D, space.index, k=5)
iso_q1, iso_q3 = isolation.quantile([0.25, 0.75])
threshold = iso_q3 + 3 * (iso_q3 - iso_q1)
mz = pd.DataFrame({c: cleaning.univariate_scores(clean, trn, c)["modified_z"] for c in cleaning.NUMERIC})
lonely = isolation[(isolation > threshold) & unremarkable].sort_values(ascending=False).index
report = clean.loc[lonely, ["Audio_Song", "Artist", "Title"] + cleaning.NUMERIC].copy()
report["distance to 5th neighbour"] = isolation[lonely].round(2)
report["max |z|"] = ((clean.loc[lonely, cleaning.NUMERIC] - clean.loc[trn, cleaning.NUMERIC].mean())
                     / clean.loc[trn, cleaning.NUMERIC].std()).abs().max(axis=1).round(2)
report["MAD flags it"] = by_criterion["modified z > 3.5"].reindex(lonely).to_numpy()
report["DBSCAN noise"] = pd.Series(dbscan_flag, index=space.index).reindex(lonely).to_numpy()
report["k-means flag"] = pd.Series(kmeans_flag, index=space.index).reindex(lonely).to_numpy()
print(f"distance to the 5th neighbour: median {isolation.median():.3f}; far fence {threshold:.3f}; "
      f"training songs beyond it: {int((isolation > threshold).sum())}")
print(f"isolated records that no z-score, no Tukey fence and no rule flags: {len(lonely)}")
print(report.to_string(index=False))
for index in lonely[:2]:
    print(f"\n{clean.at[index, 'Artist']} - {clean.at[index, 'Title']}: each value against its column (training songs)")
    for column in cleaning.NUMERIC:
        value = clean.at[index, column]
        if pd.notna(value):
            share = (clean.loc[trn, column] <= value).mean()
            print(f"   {column:12s} {value:10.4g}   percentile {100 * share:5.1f}   modified z {mz.at[index, column]:6.2f}")
"""))
    add(code(r"""
# 4.4.5: the most extreme flags, with what is known about the record
extreme = []
for column in ["duration_sec", "relevance", "actual_year", "year"]:
    scores = cleaning.univariate_scores(clean, trn, column)
    top = scores.loc[trn, "modified_z"].abs().sort_values(ascending=False).head(3).index
    for index in top:
        extreme.append({"column": column, "value": clean.at[index, column], "|modified z|": abs(scores.at[index, "modified_z"]),
                        "Artist": clean.at[index, "Artist"], "Title": clean.at[index, "Title"][:30],
                        "Styles": clean.at[index, "Styles"][:45], "Quadrant": clean.at[index, "Quadrant"]})
print(pd.DataFrame(extreme).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
"""))
    add(code(r"""
# 4.4.6: the four examples, chosen by the code
raw_duration = cleaning._number(songs["Duration"])
raw_z = (raw_duration - raw_duration[trn].mean()) / raw_duration[trn].std()
a = songs[masks["duration_in_milliseconds"] & trn & (raw_z.abs() > 3)].head(1)
print("(1) an error that is also an outlier:", a[["Artist", "Title", "Duration"]].to_dict("records"),
      f"z = {raw_z[a.index[0]]:.1f}" if len(a) else "")
b = pair[inside].head(1)
print("(2) an error that no univariate method flags and a rule over two columns does:",
      b[["Artist", "Title", "actual_year", "lowest_year"]].to_dict("records"),
      "max |modified z| of the two:", round(float(mz.loc[b.index, ["actual_year", "lowest_year"]].abs().max(axis=1).iloc[0]), 2) if len(b) else "")
c = report.head(1)
print("(3) suspected: no rule and no z-score or Tukey fence finds it, only the joint distribution:",
      c[["Artist", "Title"] + cleaning.NUMERIC].to_dict("records"))
d = pd.DataFrame(extreme)
d = d[d["column"] == "duration_sec"].head(1)
print("(4) an outlier that is not an error:", d.to_dict("records"))
"""))
    add(answer("4.4"))

    # ------------------------------------------------------------------ 4.5
    add(md("### 4.5 Media"))
    add(code(r"""
from PIL import Image as PILImage

dims = []
for song_id in songs["Audio_Song"]:
    path = cleaning.media_path(COVERS_DIR, song_id, ".jpg")
    if path is not None:
        with PILImage.open(path) as image:
            dims.append((song_id, image.width, image.height, image.mode))
dims = pd.DataFrame(dims, columns=["song_id", "width", "height", "mode"])
print(f"covers for the 1323 songs: {len(dims)}; missing: {len(songs) - len(dims)} "
      f"(test: {int((~songs['Audio_Song'].isin(dims['song_id']) & (songs['split'] == 'test')).sum())})")
print(dims[["width", "height"]].describe().round(0).to_string())
print(f"not square: {int((dims['width'] != dims['height']).sum())}; short side below 300 px: "
      f"{int((dims[['width', 'height']].min(axis=1) < 300).sum())}; modes: {dims['mode'].value_counts().to_dict()}")

fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(dims["width"], dims["height"], s=8, alpha=0.4, color="#555")
ax.set_xlabel("cover width (px)"); ax.set_ylabel("cover height (px)")
ax.set_title(f"Cover size, {len(dims)} covers")
save(fig, "s4_cover_sizes.png")
"""))
    add(code(r"""
import soundfile as sf

audio_info = []
for song_id, split in zip(songs["Audio_Song"], songs["split"]):
    info = sf.info(str(cleaning.media_path(AUDIO_DIR, song_id, ".mp3")))
    audio_info.append((song_id, split, info.duration, info.samplerate, info.channels))
audio_info = pd.DataFrame(audio_info, columns=["song_id", "split", "seconds", "sample_rate", "channels"])
print(audio_info["seconds"].describe().round(2).to_string())
print("sample rates:", audio_info["sample_rate"].value_counts().to_dict(), " channels:", audio_info["channels"].value_counts().to_dict())
print("excerpts shorter than 25 s:", audio_info[audio_info["seconds"] < 25][["song_id", "split", "seconds"]].to_dict("records"))
restored = pd.read_csv(TABLES_OUT / "restored_manifest.csv", dtype=str)["song_id"]
restored_seconds = pd.Series({s: sf.info(str(cleaning.media_path(AUDIO_DIR, s, ".mp3"))).duration for s in restored})
print(f"the {len(restored)} songs restored for the ceiling of Section 13: shortest excerpt "
      f"{restored_seconds.min():.2f} s ({restored_seconds.idxmin()}); shorter than 25 s: {int((restored_seconds < 25).sum())}")

lyric_words = lyric_block.reindex(songs["Audio_Song"])["n_words"]     # the lyric block is keyed by song
print(f"\nlyrics: words per song median {lyric_words.median():.0f}, min {lyric_words.min():.0f}, max {lyric_words.max():.0f}; "
      f"fewer than 20 words: {int((lyric_words < 20).sum())}")

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
axes[0].hist(audio_info["seconds"], bins=40, color="#555"); axes[0].set_xlabel("excerpt length (s)"); axes[0].set_yscale("log")
axes[1].bar([str(r) for r in sorted(audio_info["sample_rate"].unique())],
            audio_info["sample_rate"].value_counts().sort_index(), color="#555"); axes[1].set_xlabel("sample rate (Hz)")
axes[2].hist(lyric_words.dropna(), bins=40, color="#555"); axes[2].set_xlabel("words per lyric")
save(fig, "s4_media_stats.png")
"""))
    add(answer("4.5.1"))

    # ------------------------------------------------------------------ 4.6
    add(md("### 4.6 The cleaned dataset"))
    add(code(r"""
clean.to_csv(TABLES_OUT / "clean_metadata.csv", index=False)
result["rules"].to_csv(TABLES_OUT / "cleaning_rules.csv", index=False)
result["flags"].to_csv(TABLES_OUT / "detector_flags.csv", index=False)
exclusions.to_csv(TABLES_OUT / "training_exclusions.csv", index=False)

fit_songs = clean[(clean["split"] == "train") & (clean["excluded_from_training"] == 0)]
print(f"cleaned table: {len(clean)} songs; training songs used for fitting: {len(fit_songs)}; test songs: {int((clean['split'] == 'test').sum())}")

r = result["rules"].set_index("rule")
before_missing = (songs.loc[songs["split"] == "train", "Duration"] == "").sum()
after_missing = clean.loc[clean["split"] == "train", "duration_sec"].isna().sum()
decisions = pd.DataFrame([
    ("exact duplicate rows removed", f"{n_removed} rows", "none: identical copies"),
    ("training copies of a test song removed", f"{int(exclusions['reason'].str.contains('test').sum())} songs", "training songs; the test partition is unchanged"),
    ("duplicate recording inside training removed", f"{int(exclusions['reason'].str.contains('another').sum())} song", "one copy of the same recording"),
    ("Duration codes (<= 0, 9999) set to missing", f"{int(r.loc['duration_not_positive', 'caught_train'] + r.loc['duration_sentinel_9999', 'caught_train'])} values (train)", "the duration of those songs"),
    ("Duration minutes / milliseconds converted", f"{int(r.loc['duration_in_minutes', 'caught_train'] + r.loc['duration_in_milliseconds', 'caught_train'])} values (train)", "none: unit corrected"),
    ("ActualYear codes and future years set to missing", f"{int(r.loc['actual_year_sentinel', 'caught_train'] + r.loc['actual_year_future', 'caught_train'])} values (train)", "the year of those songs"),
    ("ActualYear < LowestYear flagged, both kept", f"{int(r.loc['actual_year_before_lowest', 'caught_train'])} rows (train)", "none; which value is wrong is unknown"),
    ("dates parsed from two formats", f"{int(r.loc['year_wrong_format', 'caught_train'] + r.loc['lowest_year_wrong_format', 'caught_train'])} values (train)", "the day and month (only the year is kept)"),
    ("artist spellings mapped to a canonical key", f"{int(r.loc['artist_spelling_variant', 'caught_train'])} rows (train)", "none for grouping; Artist is not a feature"),
    ("num_Genres / num_MoodsAll rebuilt from the lists", f"{len(songs)} values", "none"),
    ("outliers flagged, kept", "see 4.4", "none"),
], columns=["decision", "how many", "information lost"])
print(decisions.to_string(index=False))
print(f"\nDuration missing on training songs: {before_missing} as delivered -> {after_missing} after the rules")
"""))
    add(answer("4.6"))

    # ------------------------------------------------------------------ 5
    add(md("""
## 5. Class distribution

Read with `IMBALANCE.md`, which says two classes were subsampled to a quarter on purpose.
"""))
    add(code(r"""
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

before = raw.drop_duplicates()["Quadrant"].value_counts().reindex(QUADRANTS)   # rows as delivered, copies removed
raw_counts = raw["Quadrant"].value_counts().reindex(QUADRANTS)
after = fit_songs["Quadrant"].value_counts().reindex(QUADRANTS)
test_counts = clean.loc[clean["split"] == "test", "Quadrant"].value_counts().reindex(QUADRANTS)
table = pd.DataFrame({"metadata.csv rows": raw_counts, "unique songs": before,
                      "training, after cleaning": after, "test": test_counts}).astype(float)
table.loc["largest / smallest"] = (table.max() / table.min()).round(2)
print(table.to_string())

y_fit = fit_songs["Quadrant"].to_numpy()
majority = pd.Series(y_fit).value_counts().idxmax()
constant = np.full(len(y_fit), majority)
print(f"\nalways answering {majority} on the {len(y_fit)} training songs: accuracy {accuracy_score(y_fit, constant):.3f}, "
      f"macro F1 {f1_score(y_fit, constant, average='macro', labels=QUADRANTS, zero_division=0):.3f}, "
      f"balanced accuracy {balanced_accuracy_score(y_fit, constant):.3f}")

fig, ax = plt.subplots(figsize=(6, 3.5))
width = 0.38
ax.bar(np.arange(4) - width / 2, raw_counts.values, width, label="metadata.csv as delivered", color="#bbb")
ax.bar(np.arange(4) + width / 2, (after + test_counts).values, width,
       label="after cleaning (train used + test), one colour per quadrant", color=[COLOURS[q] for q in QUADRANTS])
ax.set_xticks(range(4), QUADRANTS); ax.set_ylabel("songs")
ax.set_ylim(0, 1.3 * max(raw_counts.max(), (after + test_counts).max()))   # room for the legend above the bars
ax.legend(fontsize=8, loc="upper right")
save(fig, "s5_class_counts.png")
"""))
    add(answer("5"))

    # ------------------------------------------------------------------ 6
    add(md("""
## 6. Evaluation of the cleaning

`truth/` is opened here for the first time. It records every modification that
was injected; the published table has defects of its own that it does not
record, so a flag absent from `truth/` is not automatically a mistake.

### 6.1 The detectors of Section 4 as classifiers
"""))
    add(code(r"""
from config import TRUTH_CELLS_CSV, TRUTH_ROWS_CSV

truth = pd.read_csv(TRUTH_CELLS_CSV, dtype={"song_id": str})
truth_rows = pd.read_csv(TRUTH_ROWS_CSV, dtype={"song_id": str})
train_ids = set(clean.loc[clean["split"] == "train", "Audio_Song"])
truth_train = truth[truth["song_id"].isin(train_ids)]
print(f"injected cells: {len(truth)}; on training songs: {len(truth_train)}")

flags = result["flags"]
# The multivariate flags of 4.4.2 join the rule and univariate flags (training songs).
multivariate_flags = pd.DataFrame(
    [(clean.at[i, "Audio_Song"], "train", "DBSCAN noise", "outlier", "|".join(cleaning.NUMERIC)) for i in space.index[dbscan_flag]]
    + [(clean.at[i, "Audio_Song"], "train", "k-means far from centroid", "outlier", "|".join(cleaning.NUMERIC)) for i in space.index[kmeans_flag]]
    + [(clean.at[i, "Audio_Song"], "train", "kNN isolation (far fence)", "outlier", "|".join(cleaning.NUMERIC))
       for i in isolation.index[isolation > threshold]],
    columns=flags.columns)
flags_train = pd.concat([flags[flags["split"] == "train"], multivariate_flags], ignore_index=True)

SOURCE = {"duration_sec": "Duration", "relevance": "Relevance", "year": "Year", "lowest_year": "LowestYear", "actual_year": "ActualYear"}
def raw_columns(columns):
    return {SOURCE.get(c, c) for c in columns.split("|")}

damaged = truth_train.groupby("song_id")["column"].apply(set)
rows = []
for detector, group in flags_train.groupby("detector"):
    kind = group["kind"].iloc[0]
    hits = [bool(damaged.get(s, set()) & raw_columns(c)) for s, c in zip(group["song_id"], group["columns"])]
    rows.append({"detector": detector, "kind": kind, "flagged": len(group), "damaged (TP)": int(sum(hits)),
                 "never damaged (FP)": len(group) - int(sum(hits)), "precision": np.mean(hits)})
detector_table = pd.DataFrame(rows).sort_values(["kind", "flagged"], ascending=[False, False])
print(detector_table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
"""))
    add(code(r"""
FAMILY = {"A2": "artist spelling", "A3": "title altered", "B1": "Duration removed", "B2": "ActualYear removed",
          "B3": "Genres removed", "B4": "Relevance removed", "C1": "Duration in ms", "C2": "Duration in minutes",
          "C3": "sentinel code", "C4": "future year", "C6": "ActualYear < LowestYear", "C7": "weights count",
          "H1": "joint outlier 1", "H2": "joint outlier 2", "H3": "Duration too long", "H4": "Relevance too high",
          "H5": "year too early"}
covered = {}
for s, c in zip(flags_train["song_id"], flags_train["columns"]):
    covered.setdefault(s, set()).update(raw_columns(c))
truth_train = truth_train.assign(found=[col in covered.get(s, set()) for s, col in zip(truth_train["song_id"], truth_train["column"])])

missing_families = {"B1": clean.set_index("Audio_Song")["duration_sec"], "B2": clean.set_index("Audio_Song")["actual_year"],
                    "B3": clean.set_index("Audio_Song")["Genres"].replace("", np.nan), "B4": clean.set_index("Audio_Song")["relevance"]}
for code_, values in missing_families.items():            # a removed value is found if it is missing after cleaning
    rows_ = truth_train["defect_code"] == code_
    truth_train.loc[rows_, "found"] = values.reindex(truth_train.loc[rows_, "song_id"]).isna().to_numpy()

families = truth_train.groupby("defect_code").agg(cells=("found", "size"), found=("found", "sum"))
families["missed"] = families["cells"] - families["found"]
families["recall"] = families["found"] / families["cells"]
families.insert(0, "family", families.index.map(FAMILY))
a1 = truth_rows[truth_rows["defect_code"] == "A1"]
print(families.to_string(float_format=lambda v: f"{v:.2f}"))
print("\nthe single-cell outliers (H) on training songs, and every detector that flagged their column:")
for _, cell in truth_train[truth_train["defect_code"].str.startswith("H")].iterrows():
    hit = flags_train[(flags_train["song_id"] == cell["song_id"])
                      & flags_train["columns"].map(lambda c: cell["column"] in raw_columns(c))]["detector"].tolist()
    print(f"  {cell['defect_code']} {cell['song_id']} {cell['column']}: {cell['original_value']} -> {cell['corrupted_value']}; "
          f"flagged by {hit}")
isolated_quiet = report["Audio_Song"].tolist()
print("\nthe record of 4.4.4 in truth/:", {s: truth[truth["song_id"] == s]["defect_code"].tolist() for s in isolated_quiet})
print(f"\nA1 (duplicated rows, all songs): {len(a1)} injected; removed as exact duplicates: "
      f"{int(a1['song_id'].isin(copies['Audio_Song']).sum())}")

fig, ax = plt.subplots(figsize=(8, 3.8))
ordered = families.sort_values("recall")
ax.barh(ordered["family"] + " (" + ordered.index + ")", ordered["recall"], color="#555")
ax.set_xlabel("recall on the training songs"); ax.set_xlim(0, 1.02)
save(fig, "s6_recall_by_family.png")
"""))
    add(code(r"""
from sklearn.metrics import average_precision_score, precision_recall_curve

# A continuous detector: |modified z-score| of Duration as delivered, scoring every training song
# whose Duration is a number. Positive = the cell was damaged (any code on Duration).
values = cleaning._number(songs.loc[songs["split"] == "train", "Duration"])
ids = songs.loc[songs["split"] == "train", "Audio_Song"]
known = values.notna()
median = values[known].median()
mad_ = (values[known] - median).abs().median()
score = (0.6745 * (values[known] - median) / mad_).abs()
duration_damaged = set(truth_train.loc[truth_train["column"] == "Duration", "song_id"])
label = ids[known].isin(duration_damaged).to_numpy()
precision, recall, thresholds = precision_recall_curve(label, score)
at = score > 3.5
op_precision, op_recall = label[at].mean(), at[label].mean()
print(f"Duration cells scored: {int(known.sum())}, damaged among them: {int(label.sum())} (prevalence {label.mean():.3f})")
print(f"average precision {average_precision_score(label, score):.3f};  at |modified z| > 3.5: precision {op_precision:.3f}, recall {op_recall:.3f}")

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(recall, precision, color="#2471a3", label="|modified z| of Duration")
ax.axhline(label.mean(), color="grey", linestyle="--", label=f"prevalence {label.mean():.2f}")
ax.scatter([op_recall], [op_precision], color="#c0392b", zorder=3, s=50, label="chosen: |modified z| > 3.5")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.legend(loc="lower left")
save(fig, "s6_pr_curve.png")
"""))
    add(code(r"""
# The mechanisms inferred in 4.2 against the mechanisms truth/ documents
inferred = pd.DataFrame([
    ("Duration", "B1", MECHANISM["Duration (blank as delivered)"]),
    ("ActualYear", "B2", MECHANISM["ActualYear (blank as delivered)"]),
    ("Genres", "B3", MECHANISM["Genres"]),
    ("Relevance", "B4", MECHANISM["Relevance"]),
], columns=["column", "code", "inferred in 4.2"])
inferred["documented in truth/"] = inferred["code"].map({"B1": "MNAR", "B2": "MAR (artist size)", "B3": "MAR (target)", "B4": "MCAR"})
print(inferred.to_string(index=False))
"""))
    add(answer("6.1"))

    add(md("### 6.2 Ten records flagged by a detector and absent from `truth/`"))
    add(code(r"""
from config import ORIGINAL_METADATA_CSV

original = pd.read_csv(ORIGINAL_METADATA_CSV, dtype=str, keep_default_na=False).drop_duplicates("Audio_Song").set_index("Audio_Song")
outlier_flags = flags_train[flags_train["kind"] == "outlier"]
candidates = outlier_flags[~outlier_flags["song_id"].isin(set(truth_train["song_id"]))]
strength = candidates.groupby("song_id")["detector"].agg(list).map(lambda d: sorted(set(d)))
picked = strength.map(len).sort_values(ascending=False, kind="stable").head(10).index   # ties: by song id
by_song = clean.set_index("Audio_Song")
ten = by_song.loc[picked, ["Artist", "Title", "Quadrant", "duration_sec", "relevance", "year", "lowest_year", "actual_year"]].copy()
ten["published Duration"] = original.reindex(picked)["Duration"]
ten["detectors"] = strength[picked].map(len)
print(f"outlier-flagged training records absent from truth/: {strength.size}; the ten flagged by the most detectors:")
print(ten.to_string())
print("\nwhat flags each of them, and its styles:")
for song in picked:
    print(f"  {by_song.at[song, 'Artist']}, {by_song.at[song, 'Title']}: {'; '.join(strength[song])}")
    print(f"      styles: {by_song.at[song, 'Styles']}")
years = clean.loc[trn, "year"].dropna()
print(f"\ntraining songs with a year: {len(years)}; median year {years.median():.0f}; "
      f"before 1970: {int((years < 1970).sum())}; before 1960: {int((years < 1960).sum())}")
"""))
    add(answer("6.2"))

    add(md("""
### 6.3 Imputation methods against the real values

The column is `Duration`: `truth/` holds the values that the damage removed.
"""))
    add(code(r"""
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

work = (clean[(clean["split"] == "train")].set_index("Audio_Song")
        [["duration_sec", "relevance", "actual_year", "year"]].astype(float))
b1 = truth_train[(truth_train["defect_code"] == "B1") & (truth_train["original_is_missing"] == 0)]
real = pd.to_numeric(b1.set_index("song_id")["original_value"])
assert work.loc[real.index, "duration_sec"].isna().all()

# The chained imputer stops at max_iter without meeting its tolerance; the imputed
# durations are the same at 10 and at 50 iterations, so the warning is silenced.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def methods():
    return {"median": SimpleImputer(strategy="median"), "mean": SimpleImputer(strategy="mean"),
            "kNN (k=5)": KNNImputer(n_neighbors=5), "iterative": IterativeImputer(random_state=SEED, max_iter=10)}

def impute(frame, method):
    centre, spread = frame.mean(), frame.std()                 # standardise, so kNN and the regression see one scale
    filled = method.fit_transform((frame - centre) / spread)
    return pd.DataFrame(filled, index=frame.index, columns=frame.columns) * spread + centre

def errors(filled, cells, values):
    error = filled.loc[cells, "duration_sec"].to_numpy() - values.to_numpy()
    return float(np.sqrt(np.mean(error ** 2))), float(np.mean(error))

rows = []
for name, method in methods().items():
    rmse, bias = errors(impute(work, method), real.index, real)
    rows.append({"cells": f"B1, real values (n={len(real)})", "method": name, "RMSE (s)": rmse, "bias (s)": bias})
rng = np.random.default_rng(SEED)
observed = work.index[work["duration_sec"].notna()]
masked = observed[rng.random(len(observed)) < 0.20]
hidden = work.loc[masked, "duration_sec"].copy()
work_mcar = work.copy()
work_mcar.loc[masked, "duration_sec"] = np.nan
for name, method in methods().items():
    rmse, bias = errors(impute(work_mcar, method), masked, hidden)
    rows.append({"cells": f"MCAR mask (n={len(masked)})", "method": name, "RMSE (s)": rmse, "bias (s)": bias})
imputation = pd.DataFrame(rows)
imputation.to_csv(TABLES_OUT / "section6_imputation.csv", index=False)
print(imputation.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
print(f"\nobserved training durations: mean {work['duration_sec'].mean():.1f} s, SD {work['duration_sec'].std():.1f}")
print(f"durations the damage removed: mean {real.mean():.1f} s, SD {real.std():.1f}")
"""))
    add(answer("6.3"))

    add(md("### 6.4 What these numbers allow one to conclude about columns with no ground truth"))
    add(answer("6.4"))

    return notebook(cells)


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    path = NOTEBOOKS / "01_data.ipynb"
    path.write_text(json.dumps(part1(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
