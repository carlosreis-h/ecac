"""Sections 1-3 — inventory, exploratory analysis and the leakage check.

Produces, in outputs/:

  tables/columns_inventory.csv        one row per column: type, missing, unique, association
  tables/association_by_column.csv    association with the quadrant, by variable type
  tables/artist_counts.csv            songs per artist, and the test overlap
  tables/leakage_probe.csv            how well each candidate column predicts the quadrant
  tables/missingness_by_quadrant.csv
  figures/assoc_bar.png
  figures/missing_map.png
  figures/artist_hist.png
  figures/quadrant_bar.png

Run:

    python src/run_eda.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

from cleaning import parse_year
from config import FIGURES, METADATA_CSV, QUADRANTS, SEED, TABLES_OUT, TEST_CSV

CATEGORICAL_TAGS = ["Moods", "MoodsAll", "Genres", "Themes", "Styles", "Artist", "AllMusic Extraction Date"]
NUMERIC_AS_READ = ["Relevance", "Duration", "Sample", "num_Genres", "num_MoodsAll"]


def cramers_v(table: pd.DataFrame) -> float:
    """Plain Cramer V. Biased upwards when the table is sparse or has many levels."""
    chi2, _, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    if n == 0:
        return float("nan")
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def cramers_v_corrected(table: pd.DataFrame) -> float:
    """Bergsma (2013) bias-corrected Cramer V, as taught in Lecture 2 slide 54.

    A column with almost one level per row (an identifier, a title, a URL) gets a
    plain V close to 1 without carrying any information about the target. The
    correction removes the value expected under independence, and the caller must
    still refuse to interpret high-cardinality columns.
    """
    chi2, _, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    rows, cols = table.shape
    if n <= 1 or rows < 2 or cols < 2:
        return float("nan")
    phi2 = chi2 / n
    phi2_corrected = max(0.0, phi2 - (cols - 1) * (rows - 1) / (n - 1))
    rows_corrected = rows - (rows - 1) ** 2 / (n - 1)
    cols_corrected = cols - (cols - 1) ** 2 / (n - 1)
    denominator = min(rows_corrected - 1, cols_corrected - 1)
    if denominator <= 0:
        return float("nan")
    return float(np.sqrt(phi2_corrected / denominator))


def eta_squared(groups: list[np.ndarray]) -> float:
    all_values = np.concatenate(groups)
    grand = all_values.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    total = ((all_values - grand) ** 2).sum()
    return float(between / total) if total > 0 else float("nan")


def main() -> None:
    raw = pd.read_csv(METADATA_CSV)
    unique = raw.drop_duplicates(subset=["Audio_Song"], keep="first").copy()
    test_ids = set(pd.read_csv(TEST_CSV)["Audio_Song"].astype(str))
    unique["split"] = np.where(unique["Audio_Song"].astype(str).isin(test_ids), "test", "train")
    train = unique[unique["split"] == "train"].copy()
    y = train["Quadrant"].to_numpy()

    # --- 2.1 inventory -----------------------------------------------------
    inventory = pd.DataFrame(
        {
            "column": unique.columns,
            "dtype": [str(unique[c].dtype) for c in unique.columns],
            "missing_%": [(unique[c].isna().mean() * 100) for c in unique.columns],
            "n_unique": [unique[c].nunique() for c in unique.columns],
            "example": [str(unique[c].dropna().iloc[0])[:40] if unique[c].notna().any() else "" for c in unique.columns],
        }
    )
    inventory.to_csv(TABLES_OUT / "columns_inventory.csv", index=False)
    print(f"inventory: {len(inventory)} columns")

    # --- 3.3 association with the target ----------------------------------
    n_train = len(train)
    rows = []
    for column in unique.columns:
        if column in {"Quadrant", "split"}:
            continue
        series = train[column]
        numeric = pd.to_numeric(series, errors="coerce")
        is_numeric = numeric.notna().mean() > 0.9 and series.nunique() > 10
        cardinality = int(series.nunique())
        high_cardinality = cardinality > 50
        if is_numeric:
            values = numeric.dropna()
            groups = [values[y[numeric.notna().to_numpy()] == q].to_numpy() for q in QUADRANTS]
            groups = [g for g in groups if len(g) > 1]
            if len(groups) == 4:
                stat, p = kruskal(*groups)
                rows.append(
                    {"column": column, "kind": "numeric", "measure": "eta2",
                     "value": eta_squared(groups), "p_value": float(p),
                     "cardinality": cardinality, "interpretable": True}
                )
        else:
            text = series.astype("string").fillna("__missing__")
            table = pd.crosstab(text, pd.Series(y, index=series.index))
            if table.shape[0] > 1 and table.shape[1] > 1:
                rows.append(
                    {"column": column, "kind": "categorical", "measure": "cramers_v_corrected",
                     "value": cramers_v_corrected(table), "p_value": float("nan"),
                     "cardinality": cardinality,
                     # An identifier or a free-text field has almost one level per
                     # row: no association measure is interpretable there.
                     "interpretable": (not high_cardinality) and table.shape[0] < n_train / 5}
                )

    association = pd.DataFrame(rows).sort_values("value", ascending=False)
    association.to_csv(TABLES_OUT / "association_by_column.csv", index=False)
    interpretable = association[association["interpretable"]]
    print("\ntop interpretable associations with the quadrant (training songs):")
    print(interpretable.head(12).to_string(index=False))
    print("\nhigh-cardinality or identifier-like columns (association not interpretable):")
    print(association[~association["interpretable"]][["column", "value", "cardinality"]].head(12).to_string(index=False))

    # --- 3.3 leakage probe: one column, kNN, 5-fold -----------------------
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def probe_numeric(column: str) -> tuple[float, float]:
        values = pd.to_numeric(train[column], errors="coerce").to_numpy().reshape(-1, 1)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kneighborsclassifier", KNeighborsClassifier(n_neighbors=5)),
        ])
        predicted = cross_val_predict(pipe, values, y, cv=cv)
        return (
            float(f1_score(y, predicted, labels=QUADRANTS, average="macro", zero_division=0)),
            float(accuracy_score(y, predicted)),
        )

    def probe_tags(column: str) -> tuple[float, float]:
        text = train[column].fillna("")
        vectorizer = CountVectorizer(
            tokenizer=lambda value: [t.strip().lower() for t in value.split(",") if t.strip()],
            binary=True, min_df=5, token_pattern=None,
        )
        matrix = vectorizer.fit_transform(text)
        model = LogisticRegression(max_iter=2000)
        predicted = cross_val_predict(model, matrix, y, cv=cv)
        return (
            float(f1_score(y, predicted, labels=QUADRANTS, average="macro", zero_division=0)),
            float(accuracy_score(y, predicted)),
        )

    probes = []
    for column in ["Relevance", "Duration", "Sample", "num_Genres", "num_MoodsAll"]:
        f1, acc = probe_numeric(column)
        probes.append({"column": column, "f1_macro": f1, "accuracy": acc})
    for column in ["Moods", "MoodsAll", "Genres", "Themes", "Styles"]:
        f1, acc = probe_tags(column)
        probes.append({"column": column, "f1_macro": f1, "accuracy": acc})
    probe_frame = pd.DataFrame(probes).sort_values("f1_macro", ascending=False)
    probe_frame.to_csv(TABLES_OUT / "leakage_probe.csv", index=False)
    print("\nleakage probe (5-fold, one column at a time):")
    print(probe_frame.to_string(index=False))

    # --- 3.5 artists -------------------------------------------------------
    unique["artist_key"] = (
        unique["Artist"].astype(str).str.lower()
        .str.replace(r"[^a-z0-9 ]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    train = unique[unique["split"] == "train"].copy()
    test_rows = unique[unique["split"] == "test"].copy()

    counts = unique["artist_key"].value_counts()
    artist_table = counts.rename_axis("artist_key").reset_index(name="songs")
    artist_table.to_csv(TABLES_OUT / "artist_counts.csv", index=False)

    train_keys = set(train["artist_key"])
    shared = test_rows["artist_key"].isin(train_keys)
    majority = train.groupby("artist_key")["Quadrant"].agg(lambda s: s.value_counts().idxmax())
    predicted = test_rows["artist_key"].map(majority)
    agreement = (predicted[shared] == test_rows.loc[shared, "Quadrant"]).mean()

    spellings = unique.groupby("artist_key")["Artist"].nunique()
    artist_summary = {
        "artists": int(len(counts)),
        "songs_per_artist_mean": float(counts.mean()),
        "songs_per_artist_median": float(counts.median()),
        "songs_per_artist_max": int(counts.max()),
        "artists_with_more_than_one_song": int((counts > 1).sum()),
        "canonical_keys_with_more_than_one_spelling": int((spellings > 1).sum()),
        "test_songs": int(len(test_rows)),
        "test_songs_sharing_an_artist": int(shared.sum()),
        "share_sharing_an_artist": float(shared.mean()),
        "artist_majority_agrees_among_shared": float(agreement),
    }
    print("\nartists:")
    for key, value in artist_summary.items():
        print(f"  {key:45s} {value}")

    # --- missingness by quadrant -----------------------------------------
    missing_by_class = train.groupby("Quadrant").apply(lambda g: g.isna().mean() * 100, include_groups=False).T
    missing_by_class.to_csv(TABLES_OUT / "missingness_by_quadrant.csv")
    print("\nmissing rate by quadrant, selected columns:")
    print(missing_by_class.loc[["Duration", "ActualYear", "Genres", "Relevance", "Themes", "LowestYear"]].round(1).to_string())

    # --- figures ----------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    top = interpretable.head(14).iloc[::-1]
    ax.barh(top["column"], top["value"], color="#2b6cb0")
    ax.set_xlabel("association with the quadrant (Cramer V corrected, or eta squared)")
    ax.set_title("Which single column predicts the quadrant best?")
    fig.tight_layout()
    fig.savefig(FIGURES / "assoc_bar.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    counts_class = unique["Quadrant"].value_counts().reindex(QUADRANTS)
    ax.bar(counts_class.index, counts_class.values, color="#2b6cb0")
    for index, value in enumerate(counts_class.values):
        ax.text(index, value + 8, str(value), ha="center")
    ax.set_ylabel("songs")
    ax.set_title("Class distribution (1323 unique songs); ratio 4.04:1")
    fig.tight_layout()
    fig.savefig(FIGURES / "quadrant_bar.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(counts.values, bins=40)
    ax.set_yscale("log")
    ax.set_xlabel("songs per artist (canonical key)")
    ax.set_ylabel("number of artists (log)")
    ax.set_title("Most artists have one song; a few have many")
    fig.tight_layout()
    fig.savefig(FIGURES / "artist_hist.png", dpi=150)
    plt.close(fig)

    columns_to_map = ["Duration", "ActualYear", "Genres", "Relevance", "LowestYear", "Themes", "Styles", "Moods"]
    missing_matrix = train[columns_to_map].isna().astype(int)
    order = missing_matrix.sum(axis=1).sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(missing_matrix.loc[order].to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xticks(range(len(columns_to_map)))
    ax.set_xticklabels(columns_to_map, rotation=45, ha="right")
    ax.set_ylabel("song (ordered by number of missing fields)")
    ax.set_title("Missing-value map, training songs")
    fig.tight_layout()
    fig.savefig(FIGURES / "missing_map.png", dpi=150)
    plt.close(fig)

    with open(TABLES_OUT / "section3_artists.json", "w", encoding="utf-8") as handle:
        json.dump(artist_summary, handle, indent=2)
    print(f"\nwrote tables and figures to {TABLES_OUT} and {FIGURES}")


if __name__ == "__main__":
    main()
