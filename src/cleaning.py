"""Section 4: the detectors, the cleaning decisions and the cleaned table.

Every detector looks at the table and returns the cells it flags. Section 4
applies them; Section 6 scores the very same flags against truth/. Nothing in
this module reads truth/ or merge_original/: the rules come from the data
dictionary, and the thresholds of the statistical detectors are estimated on
the training songs only.

Two kinds of detector, as the brief separates them:

- rule     a value that cannot be true (Section 4.3). No statistics: the data
           dictionary, or the documented meaning of the column, says it is
           impossible.
- outlier  a value that is unusual (Section 4.4). It may be perfectly true, so
           an outlier is flagged and kept, never removed on distance alone
           (Lecture 4, rule 1).

Run from the project root:

    python src/cleaning.py

Outputs in outputs/tables/:
    clean_metadata.csv      one row per unique song, cleaned columns added
    cleaning_rules.csv      one row per rule: what it caught, per split, and the action
    detector_flags.csv      one row per flagged cell: song, detector, kind, columns
    duplicate_groups.csv    groups of rows that share an audio or a lyric file
    training_exclusions.csv training songs left out of fitting, and why
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import AUDIO_DIR, LYRICS_DIR, METADATA_CSV, SEED, TABLES_OUT, TEST_CSV

CURRENT_YEAR = 2026
EXCERPT_SECONDS = 30.0      # data dictionary: audio/ holds a 30-second excerpt of each track
MILLISECONDS_ABOVE = 10_000.0  # rule duration_in_milliseconds: apart from the 9999 code, no value lies between ~700 and 30 000
SENTINEL_DURATION = {9999.0, -1.0, 0.0}
SENTINEL_YEARS = {"0", "1", "1900", "9999"}   # edge values that repeat (Lecture 3, "sentinels first")

NUMERIC = ["duration_sec", "relevance", "year", "lowest_year", "actual_year"]


# --------------------------------------------------------------------------- loading

def canonical_artist(value) -> str:
    """The grouping key of an artist (Section 4.1.5).

    Lower case; "Cure, The" read as "The Cure"; "&" read as "and"; punctuation
    removed; whitespace collapsed. Used for grouping only, never as a feature.
    """
    text = str(value).strip().lower()
    text = re.sub(r"^(.*),\s*the$", r"the \1", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return re.sub(r"\s+", " ", text).strip() or "__unknown__"


def spelling_anomalies(name: str) -> int:
    """How many formatting slips a spelling shows: stray spaces, or one case for every letter."""
    letters = re.sub(r"[^A-Za-z]", "", name)
    return (int(name != name.strip()) + int("  " in name)
            + int(len(letters) > 3 and (letters == letters.lower() or letters == letters.upper())))


def load_raw() -> pd.DataFrame:
    """metadata.csv as text, exactly as delivered. A blank cell is ''."""
    return pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)


def deduplicate(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows (identical in every column), keep the first."""
    unique = raw.drop_duplicates(keep="first").reset_index(drop=True)
    if unique["Audio_Song"].duplicated().any():
        raise ValueError("an Audio_Song repeats with different content: not an exact duplicate")
    return unique, len(raw) - len(unique)


def with_split(frame: pd.DataFrame) -> pd.DataFrame:
    test_ids = set(pd.read_csv(TEST_CSV, dtype=str)["Audio_Song"])
    out = frame.copy()
    out["split"] = np.where(out["Audio_Song"].isin(test_ids), "test", "train")
    out["artist_key"] = out["Artist"].map(canonical_artist)
    return out


def _number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace("", np.nan), errors="coerce")


def parse_year(value) -> float:
    """A 4-digit year from the formats found in the file, else NaN. Never invents one."""
    text = "" if value is None else str(value).strip()
    for pattern in (r"(\d{4})", r"(\d{4})-\d{2}-\d{2}", r"(\d{4})-\d{2}-\?\?", r"(\d{4})-\?\?-\?\?",
                    r"\d{2}/\d{2}/(\d{4})"):
        match = re.fullmatch(pattern, text)
        if match:
            return float(match.group(1))
    return np.nan


def _split_list(value) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


# --------------------------------------------------------------------------- rules (4.3)

@dataclass(frozen=True)
class Rule:
    name: str
    columns: tuple[str, ...]
    action: str
    reason: str


RULES = [
    Rule("duration_not_positive", ("Duration",), "set to missing",
         "the dictionary: duration in seconds, greater than zero; 0 and -1 also repeat as edge values"),
    Rule("duration_sentinel_9999", ("Duration",), "set to missing",
         "9999 is a code, not a length: it repeats, and it sits alone in the gap of the distribution"),
    Rule("duration_in_minutes", ("Duration",), "multiply by 60",
         "a complete track cannot be shorter than the 30-second excerpt taken from it"),
    Rule("duration_in_milliseconds", ("Duration",), "divide by 1000",
         "apart from the 9999 code, no value lies between ~700 and 30 000; above that gap the values are track lengths in ms"),
    Rule("actual_year_sentinel", ("ActualYear",), "set to missing",
         "the dictionary: four digits; 0, 1, 1900, 9999 and '195?' are codes, not years"),
    Rule("actual_year_future", ("ActualYear",), "set to missing",
         "the dictionary: not in the future"),
    Rule("actual_year_before_lowest", ("ActualYear", "LowestYear"), "flag; keep both",
         "the dictionary: LowestYear is never later than ActualYear; each value is ordinary alone"),
    Rule("weights_count_mismatch", ("MoodsAllWeights", "GenreWeights", "ThemeWeights", "StyleWeights"),
         "flag; the weights are not used", "the dictionary: one weight per tag, same number"),
    Rule("appearances_count_mismatch", ("AppearancesAlbumIDs",), "flag",
         "the dictionary: one album id per appearance, same number"),
    Rule("count_column_mismatch", ("num_Genres", "num_MoodsAll"), "rebuild from the list",
         "the dictionary: the number of tags in the list"),
    Rule("allmusic_id_sentinel", ("AllMusic Id",), "set to missing",
         "'not_found' is a code, not an identifier"),
    Rule("year_wrong_format", ("Year",), "parse both formats explicitly",
         "the dictionary: YYYY-MM-DD; a DD/MM/YYYY value is the right date in the wrong format"),
    Rule("lowest_year_wrong_format", ("LowestYear",), "parse both formats explicitly",
         "the dictionary: DD/MM/YYYY"),
    Rule("artist_spelling_variant", ("Artist",), "canonical key for grouping",
         "the dictionary: one spelling per artist; this row differs from the cleanest spelling of its artist"),
    Rule("title_formatting", ("Title",), "flag; the title is not a feature as text",
         "whitespace at the ends or doubled, curly apostrophes, or a title written all in one case"),
]
RULE_BY_NAME = {rule.name: rule for rule in RULES}


def rule_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """For each rule, a boolean mask over the rows of `frame` (one row per song)."""
    masks: dict[str, pd.Series] = {}
    duration = _number(frame["Duration"])
    masks["duration_not_positive"] = duration <= 0
    masks["duration_sentinel_9999"] = duration == 9999
    masks["duration_in_minutes"] = (duration > 0) & (duration < EXCERPT_SECONDS)
    masks["duration_in_milliseconds"] = (duration > MILLISECONDS_ABOVE) & (duration != 9999)

    actual_text = frame["ActualYear"].str.strip()
    actual_is_code = actual_text.isin(SENTINEL_YEARS) | (
        (actual_text != "") & ~actual_text.str.fullmatch(r"\d{4}")
    )
    masks["actual_year_sentinel"] = actual_is_code
    actual = _number(actual_text.where(~actual_is_code, ""))
    masks["actual_year_future"] = actual > CURRENT_YEAR
    actual_valid = actual.where(actual <= CURRENT_YEAR)
    lowest = frame["LowestYear"].map(parse_year)
    masks["actual_year_before_lowest"] = actual_valid.notna() & lowest.notna() & (actual_valid < lowest)

    def count_mismatch(tags: str, weights: str) -> pd.Series:
        n_tags = frame[tags].map(lambda v: len(_split_list(v)))
        n_weights = frame[weights].map(lambda v: len(_split_list(v)))
        return (n_tags > 0) & (n_weights > 0) & (n_tags != n_weights)

    masks["weights_count_mismatch"] = (
        count_mismatch("MoodsAll", "MoodsAllWeights") | count_mismatch("Genres", "GenreWeights")
        | count_mismatch("Themes", "ThemeWeights") | count_mismatch("Styles", "StyleWeights")
    )
    masks["appearances_count_mismatch"] = count_mismatch("AppearancesTrackIDs", "AppearancesAlbumIDs")

    def stated_count_differs(count_column: str, list_column: str) -> pd.Series:
        stated = _number(frame[count_column])
        actual_count = frame[list_column].map(lambda v: len(_split_list(v)))
        return stated.notna() & (stated != actual_count)

    masks["count_column_mismatch"] = (stated_count_differs("num_Genres", "Genres")
                                      | stated_count_differs("num_MoodsAll", "MoodsAll"))
    masks["allmusic_id_sentinel"] = frame["AllMusic Id"].str.strip().str.lower() == "not_found"
    masks["year_wrong_format"] = frame["Year"].str.fullmatch(r"\d{2}/\d{2}/\d{4}")
    masks["lowest_year_wrong_format"] = (frame["LowestYear"] != "") & ~frame["LowestYear"].str.fullmatch(
        r"\d{2}/\d{2}/\d{4}")

    # One spelling per artist: where a key has several, the reference is the spelling
    # with the fewest formatting slips, then the most frequent, then the first by name.
    keys = frame["Artist"].map(canonical_artist)

    def reference(spellings: pd.Series) -> str:
        counts = spellings.value_counts()
        return min(counts.index, key=lambda s: (spelling_anomalies(s), -counts[s], s))

    usual = frame.assign(key=keys).groupby("key")["Artist"].agg(reference)
    masks["artist_spelling_variant"] = frame["Artist"] != keys.map(usual)

    title = frame["Title"]
    letters = title.str.replace(r"[^A-Za-z]", "", regex=True)
    masks["title_formatting"] = (
        (title != title.str.strip()) | title.str.contains("  ", regex=False)
        | title.str.contains("[‘’]", regex=True)
        | ((letters.str.len() > 3) & ((letters == letters.str.lower()) | (letters == letters.str.upper())))
    )
    return {name: mask.fillna(False).astype(bool) for name, mask in masks.items()}


def apply_rules(frame: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame:
    """The cleaned numeric columns. The raw text columns are kept unchanged beside them."""
    out = frame.copy()
    duration = _number(frame["Duration"])
    duration = duration.mask(masks["duration_not_positive"] | masks["duration_sentinel_9999"])
    duration = duration.where(~masks["duration_in_minutes"], duration * 60.0)
    duration = duration.where(~masks["duration_in_milliseconds"], duration / 1000.0)
    out["duration_sec"] = duration

    actual = _number(frame["ActualYear"].where(~masks["actual_year_sentinel"], ""))
    out["actual_year"] = actual.mask(masks["actual_year_future"])
    out["year"] = frame["Year"].map(parse_year)
    out["lowest_year"] = frame["LowestYear"].map(parse_year)
    out["relevance"] = _number(frame["Relevance"])
    out["allmusic_id"] = frame["AllMusic Id"].mask(masks["allmusic_id_sentinel"], "")
    out["num_genres"] = frame["Genres"].map(lambda v: len(_split_list(v)))
    out["num_moodsall"] = frame["MoodsAll"].map(lambda v: len(_split_list(v)))
    out["year_before_lowest"] = masks["actual_year_before_lowest"].astype(int)
    return out


# --------------------------------------------------------------------------- outliers (4.4)

def univariate_scores(clean: pd.DataFrame, train: pd.Series, column: str) -> pd.DataFrame:
    """z-score, MAD-based modified z-score and Tukey distance, centred on the training rows."""
    values = clean[column].astype(float)
    reference = values[train].dropna()
    mean, sd = reference.mean(), reference.std(ddof=1)
    median = reference.median()
    mad = (reference - median).abs().median()
    q1, q3 = reference.quantile([0.25, 0.75])
    iqr = q3 - q1
    return pd.DataFrame({
        "z": (values - mean) / sd,
        "modified_z": 0.6745 * (values - median) / mad if mad > 0 else np.nan,
        "tukey_low": q1 - 1.5 * iqr, "tukey_high": q3 + 1.5 * iqr,
        "tukey_far_low": q1 - 3 * iqr, "tukey_far_high": q3 + 3 * iqr,
        "value": values,
    }, index=clean.index)


UNIVARIATE = {"z > 3": lambda s: s["z"].abs() > 3,
              "modified z > 3.5": lambda s: s["modified_z"].abs() > 3.5,
              "Tukey 1.5 IQR": lambda s: (s["value"] < s["tukey_low"]) | (s["value"] > s["tukey_high"])}


def multivariate_space(clean: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    """The five numeric columns of the training songs, robust-scaled (median, IQR).

    Missing values stay missing. Filling them with the median would invent
    inconsistent records (a 1961 release with a 1997 ActualYear) and make them
    look isolated, so distances are computed on the coordinates both records have.
    """
    space = clean.loc[train, NUMERIC].astype(float)
    median = space.median()
    iqr = (space.quantile(0.75) - space.quantile(0.25)).replace(0, 1.0)
    return (space - median) / iqr


def pairwise_distances(space: pd.DataFrame) -> np.ndarray:
    """Euclidean distance on the coordinates two records share, rescaled for the missing ones."""
    from sklearn.metrics.pairwise import nan_euclidean_distances

    distances = nan_euclidean_distances(space.to_numpy())
    # Two records with no coordinate in common are as far apart as anything in the table.
    return np.where(np.isnan(distances), np.nanmax(distances), distances)


def knn_distance(distances: np.ndarray, index: pd.Index, k: int = 5) -> pd.Series:
    """Distance from each training song to its k-th nearest other training song."""
    ordered = np.sort(distances, axis=1)          # column 0 is the song itself, at distance 0
    return pd.Series(ordered[:, k], index=index)


# --------------------------------------------------------------------------- duplicates (4.1)

def file_hash(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    return hashlib.md5(path.read_bytes()).hexdigest()


def media_path(folder: Path, file_id: str, suffix: str) -> Path | None:
    for quadrant in ("Q1", "Q2", "Q3", "Q4"):
        candidate = folder / quadrant / f"{file_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def duplicate_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that share a byte-identical audio file or lyric file (one row per member)."""
    audio = frame["Audio_Song"].map(lambda s: file_hash(media_path(AUDIO_DIR, s, ".mp3")))
    lyric = frame["Lyric_Song"].map(lambda s: file_hash(media_path(LYRICS_DIR, s, ".txt")))
    rows = []
    for evidence, hashes in (("audio", audio), ("lyrics", lyric)):
        shared = hashes[(hashes != "") & hashes.duplicated(keep=False)]
        for group_id, (_, members) in enumerate(shared.groupby(shared), start=1):
            for index in members.index:
                rows.append({"evidence": evidence, "group": f"{evidence}-{group_id}",
                             "song_id": frame.at[index, "Audio_Song"], "split": frame.at[index, "split"],
                             "Artist": frame.at[index, "Artist"], "Title": frame.at[index, "Title"],
                             "Quadrant": frame.at[index, "Quadrant"]})
    return pd.DataFrame(rows, columns=["evidence", "group", "song_id", "split", "Artist", "Title", "Quadrant"])


def training_exclusions(groups: pd.DataFrame) -> pd.DataFrame:
    """Which training songs leave the fitting set because of a duplicate (Section 4.1.6).

    - a group that crosses the test boundary: every training member leaves, the
      test member stays (the test partition is never changed);
    - a group inside the training part: the first member (by id) stays, the others leave.
    """
    rows = []
    for (evidence, group), members in groups.groupby(["evidence", "group"]):
        train_members = members[members["split"] == "train"].sort_values("song_id")
        if (members["split"] == "test").any():
            leaving, reason = train_members, f"same {evidence} file as a test song"
        else:
            leaving, reason = train_members.iloc[1:], f"same {evidence} file as another training song"
        for song_id in leaving["song_id"]:
            rows.append({"song_id": song_id, "reason": reason, "group": group})
    out = pd.DataFrame(rows, columns=["song_id", "reason", "group"])
    return out.drop_duplicates(subset="song_id", keep="first").reset_index(drop=True)


# --------------------------------------------------------------------------- the whole cleaning

def flags_long(frame: pd.DataFrame, masks: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, mask in masks.items():
        rule = RULE_BY_NAME[name]
        for index in mask[mask].index:
            rows.append({"song_id": frame.at[index, "Audio_Song"], "split": frame.at[index, "split"],
                         "detector": name, "kind": "rule", "columns": "|".join(rule.columns)})
    return pd.DataFrame(rows, columns=["song_id", "split", "detector", "kind", "columns"])


def run() -> dict[str, pd.DataFrame]:
    raw = load_raw()
    unique, n_duplicates = deduplicate(raw)
    frame = with_split(unique)
    masks = rule_masks(frame)
    clean = apply_rules(frame, masks)
    train = clean["split"] == "train"

    rules_table = pd.DataFrame([
        {"rule": rule.name, "columns": ", ".join(rule.columns),
         "caught_train": int(masks[rule.name][train].sum()),
         "caught_test": int(masks[rule.name][~train].sum()),
         "action": rule.action, "reason": rule.reason}
        for rule in RULES
    ])
    flags = flags_long(clean, masks)

    for column in NUMERIC:
        scores = univariate_scores(clean, train, column)
        for detector, rule in UNIVARIATE.items():
            hit = rule(scores).fillna(False)
            for index in hit[hit].index:
                flags.loc[len(flags)] = [clean.at[index, "Audio_Song"], clean.at[index, "split"],
                                         f"{detector} on {column}", "outlier", column]

    groups = duplicate_groups(clean)
    exclusions = training_exclusions(groups)
    clean["excluded_from_training"] = clean["Audio_Song"].isin(exclusions["song_id"]).astype(int)

    return {"clean": clean, "rules": rules_table, "flags": flags, "groups": groups,
            "exclusions": exclusions, "n_exact_duplicates": pd.DataFrame({"rows": [n_duplicates]})}


def main() -> None:
    out = run()
    out["clean"].to_csv(TABLES_OUT / "clean_metadata.csv", index=False)
    out["rules"].to_csv(TABLES_OUT / "cleaning_rules.csv", index=False)
    out["flags"].to_csv(TABLES_OUT / "detector_flags.csv", index=False)
    out["groups"].to_csv(TABLES_OUT / "duplicate_groups.csv", index=False)
    out["exclusions"].to_csv(TABLES_OUT / "training_exclusions.csv", index=False)

    clean = out["clean"]
    print(f"exact duplicate rows removed : {int(out['n_exact_duplicates']['rows'][0])}")
    print(f"unique songs                 : {len(clean)}  (train {int((clean['split'] == 'train').sum())}, "
          f"test {int((clean['split'] == 'test').sum())})")
    print(f"training songs excluded      : {len(out['exclusions'])}")
    print("\nrules:")
    print(out["rules"][["rule", "caught_train", "caught_test", "action"]].to_string(index=False))
    print(f"\nflags written: {len(out['flags'])}")


if __name__ == "__main__":
    main()
