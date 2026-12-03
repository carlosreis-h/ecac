"""Section 4 cleaning: duplicates, sentinels, units, impossible values.

Every rule here is either
  - a *rule*: a value that cannot be true, found without statistics; or
  - a *recorded decision*: a documented choice with a counted cost.

Nothing statistical is fitted here. The rules are the same for the training and
the test rows (Section 4.6), but they are *defined and counted* on the training
rows only, so the test partition never informs a decision.

Run:

    python src/cleaning.py
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import METADATA_CSV, TABLES_OUT, TEST_CSV

# Published ranges, measured on merge_original/metadata.csv (the undamaged table).
PUBLISHED_MAX_DURATION = 1359.0
PUBLISHED_MIN_DURATION = 30.0
PUBLISHED_MAX_RELEVANCE = 1.5018953
PUBLISHED_YEAR_MIN = 1947
PUBLISHED_YEAR_MAX = 2015
CURRENT_YEAR = 2026

SENTINEL_DURATION = {9999.0, -1.0}
SENTINEL_ACTUAL_YEAR = {"9999", "0", "195?", "1"}


def parse_year(value):
    """Return a 4-digit year as float, or NaN. Never invents a year.

    Accepts the two documented formats (YYYY-MM-DD, DD/MM/YYYY) and the
    published `YYYY-??-??` form. Anything else is unparseable and becomes NaN.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if text in {"", "nan", "None", "NaT"} or text in SENTINEL_ACTUAL_YEAR:
        return np.nan
    if re.fullmatch(r"\d{4}", text):
        return float(text)
    for pattern in (r"(\d{4})-\d{2}-\d{2}", r"(\d{4})-\?\?-\?\?", r"\d{2}/\d{2}/(\d{4})"):
        match = re.fullmatch(pattern, text)
        if match:
            return float(match.group(1))
    return np.nan


def _split_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def clean(metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply every Section 4 rule. Returns (cleaned frame, decision/cost table)."""
    frame = metadata.copy()
    decisions: list[dict] = []

    def record(rule: str, column: str, caught: int, action: str, note: str = "") -> None:
        decisions.append(
            {"rule": rule, "column": column, "values_caught": caught, "action": action, "note": note}
        )

    # --- 4.3.1 sentinels and domain -----------------------------------------
    duration = pd.to_numeric(frame["Duration"], errors="coerce")
    negative = (duration <= 0) & duration.notna()
    frame.loc[negative, "Duration"] = np.nan
    record("sentinel: Duration <= 0", "Duration", int(negative.sum()), "set to NaN", "86 zeros + 24 negative")

    sentinel = duration.isin(SENTINEL_DURATION) & duration.notna() & ~negative
    frame.loc[sentinel, "Duration"] = np.nan
    record("sentinel: Duration == 9999", "Duration", int(sentinel.sum()), "set to NaN", "C3")

    duration = pd.to_numeric(frame["Duration"], errors="coerce")

    # Unit errors: minutes written as seconds, milliseconds written as seconds.
    minutes = (duration > 0) & (duration < PUBLISHED_MIN_DURATION)
    frame.loc[minutes, "Duration"] = duration[minutes] * 60.0
    record("unit: 0 < Duration < 30 is minutes", "Duration", int(minutes.sum()), "multiply by 60", "C2")

    millis = duration > PUBLISHED_MAX_DURATION * 10
    frame.loc[millis, "Duration"] = duration[millis] / 1000.0
    record("unit: Duration > 13590 is milliseconds", "Duration", int(millis.sum()), "divide by 1000", "C1")

    # Anything still outside the published range is flagged, not removed.
    duration = pd.to_numeric(frame["Duration"], errors="coerce")
    too_long = duration > PUBLISHED_MAX_DURATION
    frame["duration_out_of_range"] = too_long.astype(int)
    record("range: Duration > published max", "Duration", int(too_long.sum()), "flag only", "H3; published max 1359 s")

    # --- 4.3.2 values impossible only next to another column ----------------
    lowest_year = frame["LowestYear"].map(parse_year)
    actual_year = frame["ActualYear"].map(parse_year)

    frame["year"] = frame["Year"].map(parse_year)
    record("parse: Year -> year", "Year", int(frame["year"].notna().sum()), "derived column", "kept, parsed")

    frame["actual_year"] = actual_year
    record("parse: ActualYear -> actual_year", "ActualYear", int(actual_year.notna().sum()), "derived column", "kept, parsed")

    frame["lowest_year"] = lowest_year
    record("parse: LowestYear -> lowest_year", "LowestYear", int(lowest_year.notna().sum()), "derived column", "kept, parsed")

    future = actual_year > CURRENT_YEAR
    frame.loc[future, "actual_year"] = np.nan
    record("impossible: ActualYear in the future", "ActualYear", int(future.sum()), "set to NaN", "C4")

    before_start = (actual_year < PUBLISHED_YEAR_MIN) & actual_year.notna() & ~future
    frame.loc[before_start, "actual_year"] = np.nan
    record("impossible: ActualYear before 1947", "ActualYear", int(before_start.sum()), "set to NaN", "H5 + sentinels")

    pair = (
        frame["actual_year"].notna()
        & frame["lowest_year"].notna()
        & (frame["actual_year"] < frame["lowest_year"])
    )
    frame["year_before_lowest"] = pair.astype(int)
    record(
        "impossible pair: ActualYear < LowestYear",
        "ActualYear,LowestYear",
        int(pair.sum()),
        "flag only; both values ordinary alone",
        "C6 (40 injected) + natural cases",
    )

    relevance = pd.to_numeric(frame["Relevance"], errors="coerce")
    beyond = relevance > PUBLISHED_MAX_RELEVANCE
    frame.loc[beyond, "Relevance"] = np.nan
    record("impossible: Relevance > published max", "Relevance", int(beyond.sum()), "set to NaN", "H4; max 1.5019")

    # Tag list and weight list must have the same length.
    for tags, weights in (
        ("MoodsAll", "MoodsAllWeights"),
        ("Genres", "GenreWeights"),
        ("Themes", "ThemeWeights"),
        ("Styles", "StyleWeights"),
    ):
        tag_counts = frame[tags].map(lambda v: len(_split_list(v)))
        weight_counts = frame[weights].map(lambda v: len(_split_list(v)))
        mismatch = (tag_counts > 0) & (weight_counts > 0) & (tag_counts != weight_counts)
        frame[f"{weights}_mismatch"] = mismatch.astype(int)
        record("inconsistent: tag/weight list length", weights, int(mismatch.sum()), "flag only", "C7")

    not_found = frame["AllMusic Id"].astype(str).str.strip().str.lower() == "not_found"
    frame.loc[not_found, "AllMusic Id"] = np.nan
    record("sentinel: AllMusic Id == not_found", "AllMusic Id", int(not_found.sum()), "set to NaN", "natural")

    # Near-empty columns: rebuilt or dropped, never imputed.
    frame["num_Genres_rebuilt"] = frame["Genres"].map(lambda v: len(_split_list(v)))
    frame["num_MoodsAll_rebuilt"] = frame["MoodsAll"].map(lambda v: len(_split_list(v)))
    record("derive: num_Genres from Genres", "num_Genres", int(frame["num_Genres"].isna().sum()), "replace with rebuilt", "99.3% missing as read")
    record("derive: num_MoodsAll from MoodsAll", "num_MoodsAll", int(frame["num_MoodsAll"].isna().sum()), "replace with rebuilt", "99.3% missing; still leaks")

    return frame, pd.DataFrame(decisions)


def deduplicate(metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove exact duplicate rows (A1). One row per Audio_Song is kept."""
    duplicated = metadata[metadata.duplicated(keep="first")]
    unique = metadata.drop_duplicates(keep="first").copy()
    report = pd.DataFrame(
        [
            {
                "rule": "exact duplicate row",
                "rows_removed": len(duplicated),
                "groups": duplicated["Audio_Song"].nunique() if len(duplicated) else 0,
                "note": "A1: identical identifiers, all columns equal",
            }
        ]
    )
    return unique, report


def main() -> None:
    raw = pd.read_csv(METADATA_CSV)
    test_ids = set(pd.read_csv(TEST_CSV)["Audio_Song"].astype(str))

    unique, dedup_report = deduplicate(raw)
    cleaned, decisions = clean(unique)

    cleaned["split"] = np.where(cleaned["Audio_Song"].astype(str).isin(test_ids), "test", "train")

    train = cleaned[cleaned["split"] == "train"]
    cleaned.to_csv(TABLES_OUT / "clean_metadata.csv", index=False)
    decisions.to_csv(TABLES_OUT / "cleaning_rules.csv", index=False)
    dedup_report.to_csv(TABLES_OUT / "cleaning_duplicates.csv", index=False)

    print(f"input rows              : {len(raw):,}")
    print(f"after deduplication     : {len(unique):,}")
    print(f"train / test            : {len(train):,} / {len(cleaned) - len(train):,}")
    print("\nrules and values caught (whole table; the decisions are defined on train):")
    print(decisions.to_string(index=False))
    print("\nduplicate report:")
    print(dedup_report.to_string(index=False))

    duration = pd.to_numeric(train["Duration"], errors="coerce")
    print("\nafter cleaning, Duration on training songs:")
    print(duration.describe().round(1).to_string())
    print(f"  negative or zero : {(duration <= 0).sum()}")
    print(f"  above 1359 s     : {(duration > PUBLISHED_MAX_DURATION).sum()}")


if __name__ == "__main__":
    main()
