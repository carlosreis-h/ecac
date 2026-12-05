"""Section 3.3 / 3.4 - how well does each column alone predict the quadrant?

The question the brief asks is predictive power, not a coefficient, so each
column is probed with a small model inside 5-fold cross-validation:

  numeric columns        kNN on that one column (median imputer, scaler)
  Year, LowestYear       the same kNN on the year the date names (cleaning.parse_year)
  tag lists              logistic regression on the multi-hot encoding
  other columns          logistic regression on one-hot
  Artist                 leave-one-out majority vote of the other songs of the
                         artist (the grouping key of 4.1.5, cleaning.canonical_artist)

A column is numeric when more than 90 % of its present values read as numbers and
it takes more than 10 values; its missing values are filled with the median of the
training folds.

Every probe is fitted inside the fold, so the number is honest. Identifiers are
reported too, but with a role label: their score measures memorisation, not
information, and the report must say so.

Run:

    python src/run_predictive_power.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cleaning import canonical_artist, parse_year
from config import FIGURES, METADATA_CSV, QUADRANTS, ROOT, SEED, TABLES_OUT, TEST_CSV

TAG_COLUMNS = ["Moods", "MoodsAll", "Genres", "Themes", "Styles"]
WEIGHT_COLUMNS = ["MoodsAllWeights", "GenreWeights", "ThemeWeights", "StyleWeights"]
DATE_COLUMNS = ["Year", "LowestYear"]       # dates in mixed formats (YYYY-MM-DD, DD/MM/YYYY, YYYY)

ROLE = {
    "Audio_Song": "identifier",
    "Lyric_Song": "identifier",
    "AllMusic Id": "identifier",
    "Title": "identifier (free text)",
    "SampleURL": "identifier (URL)",
    "AppearancesTrackIDs": "identifier list",
    "AppearancesAlbumIDs": "identifier list",
    "Artist": "group",
    "AllMusic Extraction Date": "administrative",
    "Sample": "administrative",
    "Relevance": "collection artefact",
    "Year": "measurement (release date)",
    "LowestYear": "measurement (release date)",
    "ActualYear": "measurement (release date)",
    "Duration": "measurement",
    "Moods": "target-adjacent tag list",
    "MoodsAll": "target-adjacent tag list",
    "MoodsAllWeights": "target-adjacent weights",
    "Genres": "tag list",
    "GenreWeights": "weights",
    "Themes": "tag list",
    "Styles": "tag list",
    "ThemeWeights": "weights",
    "StyleWeights": "weights",
    "num_Genres": "derived count",
    "num_MoodsAll": "derived count",
}


def _scores(y, predicted) -> tuple[float, float]:
    return (
        float(f1_score(y, predicted, labels=QUADRANTS, average="macro", zero_division=0)),
        float(accuracy_score(y, predicted)),
    )


def _numeric_share(series: pd.Series) -> float:
    """Share of the present values that read as numbers (a missing value is not counted)."""
    present = series.dropna()
    return float(pd.to_numeric(present, errors="coerce").notna().mean()) if len(present) else 0.0


def _probe_numeric(series: pd.Series, y, cv) -> tuple[float, float]:
    values = pd.to_numeric(series, errors="coerce").to_numpy().reshape(-1, 1)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kneighborsclassifier", KNeighborsClassifier(n_neighbors=5)),
        ]
    )
    return _scores(y, cross_val_predict(pipe, values, y, cv=cv))


def _probe_tags(series: pd.Series, y, cv) -> tuple[float, float]:
    text = series.astype("string").fillna("")
    vectorizer = CountVectorizer(
        tokenizer=lambda value: [t.strip().lower() for t in value.split(",") if t.strip()],
        binary=True, min_df=5, token_pattern=None,
    )
    matrix = vectorizer.fit_transform(text)
    return _scores(y, cross_val_predict(LogisticRegression(max_iter=2000), matrix, y, cv=cv))


def _probe_categories(series: pd.Series, y, cv) -> tuple[float, float]:
    tensor = series.astype("string").fillna("__missing__").to_numpy().reshape(-1, 1)
    pipe = Pipeline(
        [
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ("model", LogisticRegression(max_iter=2000)),
        ]
    )
    return _scores(y, cross_val_predict(pipe, tensor, y, cv=cv))


def _probe_artist(series: pd.Series, y) -> tuple[float, float]:
    """Leave-one-out majority vote: each song is predicted by the other songs of the same artist."""
    keys = series.map(canonical_artist).to_numpy()
    from collections import defaultdict

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for key, label in zip(keys, y):
        counts[key][label] += 1
    global_majority = pd.Series(y).value_counts().idxmax()
    predicted = []
    for key, label in zip(keys, y):
        remaining = dict(counts[key])
        remaining[label] -= 1
        if sum(remaining.values()) == 0:
            predicted.append(global_majority)
        else:
            predicted.append(max(remaining.items(), key=lambda kv: kv[1])[0])
    return _scores(y, np.array(predicted))


def main() -> None:
    raw = pd.read_csv(METADATA_CSV).drop_duplicates(subset=["Audio_Song"], keep="first")
    test_ids = set(pd.read_csv(TEST_CSV)["Audio_Song"].astype(str))
    train = raw[~raw["Audio_Song"].astype(str).isin(test_ids)].reset_index(drop=True)
    y = train["Quadrant"].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    for column in raw.columns:
        if column == "Quadrant":
            continue
        series = train[column]
        role = ROLE.get(column, "measurement")
        try:
            if column in TAG_COLUMNS or column in WEIGHT_COLUMNS:
                f1, accuracy = _probe_tags(series, y, cv)
                probe = "logistic regression on multi-hot tags"
            elif column == "Artist":
                f1, accuracy = _probe_artist(series, y)
                probe = "leave-one-out artist majority"
            elif column in ("AllMusic Id", "Title", "SampleURL", "AppearancesTrackIDs", "AppearancesAlbumIDs", "Audio_Song", "Lyric_Song"):
                f1, accuracy = _probe_categories(series, y, cv)
                probe = "logistic regression on one-hot (memorisation, not information)"
            elif column in DATE_COLUMNS:
                f1, accuracy = _probe_numeric(series.map(parse_year), y, cv)
                probe = "kNN on the year of the date"
            elif _numeric_share(series) > 0.9 and series.nunique() > 10:
                f1, accuracy = _probe_numeric(series, y, cv)
                probe = "kNN on one numeric column"
            else:
                f1, accuracy = _probe_categories(series, y, cv)
                probe = "logistic regression on one-hot"
            rows.append(
                {
                    "column": column,
                    "role": role,
                    "probe": probe,
                    "cardinality": int(series.nunique()),
                    "missing_%": float(series.isna().mean() * 100),
                    "f1_macro": f1,
                    "accuracy": accuracy,
                }
            )
        except Exception as exc:  # a column that cannot be probed is reported, not hidden
            rows.append(
                {
                    "column": column, "role": role, "probe": f"failed: {type(exc).__name__}",
                    "cardinality": int(series.nunique()),
                    "missing_%": float(series.isna().mean() * 100),
                    "f1_macro": float("nan"), "accuracy": float("nan"),
                }
            )

    table = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    table.to_csv(TABLES_OUT / "column_predictive_power.csv", index=False)

    print("How well each column alone predicts the quadrant (5-fold, training songs only)\n")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n--- readable summary by role ---")
    print(table.groupby("role")[["f1_macro", "accuracy"]].max().round(3).sort_values("f1_macro", ascending=False).to_string())

    # Figure: only columns that measure something, so identifiers do not dominate.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotted = table[~table["role"].str.startswith("identifier")].head(14)
    fig, ax = plt.subplots(figsize=(9, 6))
    colours = ["#c53030" if "target-adjacent" in role else "#2b6cb0" for role in plotted["role"]]
    ax.barh(plotted["column"][::-1], plotted["f1_macro"][::-1], color=colours[::-1])
    ax.axvline(0.25, linestyle="--", color="grey", label="chance (macro F1, 4 classes)")
    ax.axvline(float(f1_score(y, np.full(len(y), "Q1"), labels=QUADRANTS, average="macro")), linestyle=":", color="black", label="majority class")
    ax.set_xlabel("macro F1 with that column alone")
    ax.set_title("Predictive power of a single column (red = target-adjacent)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "predictive_power.png", dpi=150)
    plt.close(fig)
    print(f"\nwrote {(TABLES_OUT / 'column_predictive_power.csv').relative_to(ROOT)} "
          f"and {(FIGURES / 'predictive_power.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
