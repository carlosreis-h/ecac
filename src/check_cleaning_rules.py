"""Check which injected defects each cleaning rule catches, against truth/.

This is a *diagnostic* run for the developer, not the Section 6 evaluation:
it tells us whether a rule is well formed. Section 6 does the honest evaluation
(found / missed / false alarms) from truth_cells.csv and truth_rows.csv.
"""

from __future__ import annotations

import pandas as pd

from cleaning import PUBLISHED_MAX_DURATION, PUBLISHED_YEAR_MIN, SENTINEL_DURATION, parse_year
from config import METADATA_CSV, TEST_CSV, TRUTH_CELLS_CSV, TRUTH_ROWS_CSV


def main() -> None:
    raw = pd.read_csv(METADATA_CSV)
    truth = pd.read_csv(TRUTH_CELLS_CSV)
    truth_rows = pd.read_csv(TRUTH_ROWS_CSV)
    test_ids = set(pd.read_csv(TEST_CSV)["Audio_Song"].astype(str))
    raw = raw.drop_duplicates(subset=["Audio_Song"], keep="first")

    print(f"truth cells: {len(truth)}  truth rows: {len(truth_rows)}")
    print(f"truth cells whose song is in the metadata: {truth['song_id'].isin(raw['Audio_Song']).sum()}")
    print(f"truth cells on test songs: {truth['song_id'].isin(test_ids).sum()}")

    print("\n--- recovery by code ---")
    for code in sorted(truth["defect_code"].unique()):
        rows = truth[truth["defect_code"] == code]
        in_table = rows["song_id"].isin(raw["Audio_Song"])
        print(f"{code:3s} injected={len(rows):4d}  song still in table={int(in_table.sum()):4d}")

    # C6: ActualYear < LowestYear
    sub = truth[truth["defect_code"] == "C6"].copy()
    sub = sub[sub["song_id"].isin(raw["Audio_Song"])]
    lookup = raw.set_index("Audio_Song")
    found = 0
    reasons = {"lowest_missing": 0, "actual_missing": 0, "ok": 0}
    for _, row in sub.iterrows():
        try:
            record = lookup.loc[row["song_id"]]
        except KeyError:
            continue
        lowest = parse_year(record["LowestYear"])
        actual = parse_year(record["ActualYear"])
        if pd.isna(lowest):
            reasons["lowest_missing"] += 1
        elif pd.isna(actual):
            reasons["actual_missing"] += 1
        elif actual < lowest:
            reasons["ok"] += 1
            found += 1
    print(f"\nC6 detectable by the pair rule: {found}/{len(sub)}  {reasons}")

    # C3 / C1 / C2 / C4 / H4 / H3 recovery
    print("\n--- value-level recovery ---")
    checks = [
        ("C1", "Duration", lambda v: pd.notna(v) and v > PUBLISHED_MAX_DURATION * 10),
        ("C2", "Duration", lambda v: pd.notna(v) and 0 < v < 30),
        ("C3", "Duration", lambda v: pd.notna(v) and v in SENTINEL_DURATION),
        ("C3", "ActualYear", lambda v: str(v).strip() in {"9999", "0", "195?", "1"} or (pd.notna(parse_year(v)) and parse_year(v) < PUBLISHED_YEAR_MIN)),
        ("C4", "ActualYear", lambda v: pd.notna(parse_year(v)) and parse_year(v) > 2026),
        ("H5", "ActualYear", lambda v: pd.notna(parse_year(v)) and parse_year(v) < PUBLISHED_YEAR_MIN),
        ("H3", "Duration", lambda v: pd.notna(v) and v > PUBLISHED_MAX_DURATION),
        ("H4", "Relevance", lambda v: pd.notna(v) and v > 1.5018953),
    ]
    for code, column, predicate in checks:
        rows = truth[(truth["defect_code"] == code) & (truth["column"] == column)]
        if rows.empty:
            continue
        hits = 0
        for _, row in rows.iterrows():
            if row["song_id"] not in lookup.index:
                continue
            value = lookup.loc[row["song_id"], column]
            if column != "ActualYear":
                value = pd.to_numeric(value, errors="coerce")
            if predicate(value):
                hits += 1
        print(f"{code:3s} {column:11s} caught {hits:3d}/{len(rows):3d}")

    # A1 duplicates (computed on the raw table, before deduplication)
    a1 = truth_rows[truth_rows["defect_code"] == "A1"]["song_id"]
    original = pd.read_csv(METADATA_CSV)
    duplicated_ids = set(original.loc[original["Audio_Song"].duplicated(keep=False), "Audio_Song"])
    print(f"\nA1 injected: {a1.nunique()}  found by the duplicate rule: {len(duplicated_ids & set(a1))}")
    print(f"duplicate ids found in total: {len(duplicated_ids)}")


if __name__ == "__main__":
    main()
