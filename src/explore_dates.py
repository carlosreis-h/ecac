"""Parse the three date columns and report what each rule finds."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import METADATA_CSV, ORIGINAL_METADATA_CSV


def parse_year(value):
    """Return a 4-digit year as float, or NaN. Never invents a year."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if text in {"", "0", "195?", "nan", "None", "NaT"}:
        return np.nan
    if re.fullmatch(r"\d{4}", text):
        return float(text)
    match = re.fullmatch(r"(\d{4})-\d{2}-\d{2}", text)
    if match:
        return float(match.group(1))
    match = re.fullmatch(r"(\d{4})-\?\?-\?\?", text)
    if match:
        return float(match.group(1))
    match = re.fullmatch(r"\d{2}/\d{2}/(\d{4})", text)
    if match:
        return float(match.group(1))
    return np.nan


def main() -> None:
    for label, path in (("damaged", METADATA_CSV), ("published", ORIGINAL_METADATA_CSV)):
        frame = pd.read_csv(path)
        print(f"\n=== {label}: {len(frame)} rows ===")
        for column in ("Year", "LowestYear", "ActualYear"):
            parsed = frame[column].map(parse_year)
            print(
                f"{column:12s} parsed={parsed.notna().sum():5d}"
                f"  missing={parsed.isna().sum():5d}"
                f"  min={parsed.min():.0f}  max={parsed.max():.0f}"
                f"  <1947={(parsed < 1947).sum():3d}  >2026={(parsed > 2026).sum():3d}"
            )

    frame = pd.read_csv(METADATA_CSV)
    print("\nformats (digits replaced by 9):")
    for column in ("Year", "LowestYear", "ActualYear"):
        shapes = frame[column].astype(str).str.replace(r"\d", "9", regex=True).value_counts().head(6)
        print(f"\n{column}:")
        for shape, count in shapes.items():
            print(f"  {count:5d}  {shape}")

    both = frame[["Audio_Song", "LowestYear", "ActualYear"]].copy()
    both["lowest"] = both["LowestYear"].map(parse_year)
    both["actual"] = both["ActualYear"].map(parse_year)
    impossible = both[(both["lowest"].notna()) & (both["actual"].notna()) & (both["actual"] < both["lowest"])]
    print(f"\nActualYear < LowestYear: {len(impossible)}")
    if len(impossible):
        print(impossible.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
