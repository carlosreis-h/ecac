"""Section 10.1 — engineered lyric features.

Stateless: one text file in, numbers out. The only fitted object is a text
vocabulary, which belongs inside the pipeline (Section 10.6), not here.

Groups covered (the brief asks for 3 of 4):
  content    — size and richness of the vocabulary
  style      — how the words are used (function words, punctuation)
  structure  — lines, stanzas, repetition, title in the lyrics
  semantics  — VADER sentiment and Warriner-style lexical valence/arousal

The lexical norms (Warriner et al., 2013) are an external word list, never
fitted on this dataset, so using them is not a leak.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

DOCUMENTATION = [
    ("content", "n_words, n_unique_words", "tokens and distinct tokens (lowercased, letters and apostrophes)", "neither"),
    ("content", "type_token_ratio", "distinct tokens / tokens: lexical richness", "valence"),
    ("content", "mean_word_length", "mean characters per token", "neither"),
    ("content", "long_word_rate", "share of tokens with 7 or more characters", "valence"),
    ("style", "function_word_rate", "share of tokens that are function words", "valence"),
    ("style", "punctuation_rate", "punctuation marks per token", "arousal"),
    ("style", "uppercase_rate", "share of uppercase letters", "arousal"),
    ("style", "exclamation_rate", "exclamation marks per line", "arousal"),
    ("structure", "n_lines, n_stanzas", "non-empty lines and blank-line separated stanzas", "neither"),
    ("structure", "mean_line_words", "mean tokens per line", "neither"),
    ("structure", "repeated_line_rate", "share of lines that occur more than once (a chorus)", "arousal"),
    ("structure", "title_in_lyrics", "1 if the song title appears in the lyric", "neither"),
    ("semantics", "vader_compound, vader_pos, vader_neg, vader_neu", "VADER sentiment of the whole lyric", "valence"),
    ("semantics", "positive_word_rate, negative_word_rate", "share of tokens in a documented positive / negative word list", "valence"),
    ("semantics", "high_arousal_rate, low_arousal_rate", "share of tokens in a documented high / low arousal word list", "arousal"),
    ("semantics", "lex_valence_mean, lex_arousal_mean", "mean Warriner et al. (2013) valence / arousal of the tokens found in the norms (data/warriner.csv, 1-9 scale)", "both"),
]

# Transparent keyword lists, written down here so the reader can audit them.
# They are a design decision, not a fitted object: nothing is estimated from the
# corpus, so using them is not a leak (Lecture 8, rule 4).
POSITIVE_WORDS = frozenset(
    """love loved loving happy happiness joy joyful glad sweet smile laughing laugh fun beautiful
    wonderful amazing great good best better bright light dream dreams hope free sunshine sun
    paradise heaven celebrate celebration dance dancing sing singing shine shining gold golden
    heart hearts kiss kisses tender warm safe peace peaceful thank thanks blessed lucky lucky
    yes yeah alright fine nice perfect magic magical young alive life live living""".split()
)

NEGATIVE_WORDS = frozenset(
    """hate hated hating sad sadness cry crying tears tear pain painful hurt hurting broken break
    dead death die dying died alone lonely lost lose losing gone goodbye farewell never nothing
    empty dark darkness cold fear afraid scared frighten terror scream screaming war fight fighting
    blood wound wounds kill killing killed lie lies liar cheat cheating betray betrayal wrong bad
    worst worse cruel evil sin guilty shame regret sorry fail failed failure tired weary""".split()
)

HIGH_AROUSAL_WORDS = frozenset(
    """run running jump jumping shout shouting scream screaming fire burning burn fight fighting
    crash explode explosion loud fast faster rush energy power strong hard hit attack rage angry
    anger fury wild crazy insane panic terror fear afraid wake alive dance dancing party
    shout yell burn scream kick scream""".split()
)

LOW_AROUSAL_WORDS = frozenset(
    """sleep sleeping sleepy dream dreaming calm quiet still slow softly gentle soft rest resting
    peace peaceful silence silent blue lullaby drift floating float tired weary numb hushed
    whisper whispering breathe breathing dreamy calm""".split()
)

FUNCTION_WORDS = frozenset(
    """a an the and or but if then than that this these those of in on at to for from by with without
    as is are was were be been being am do does did done have has had having i you he she it we they me
    him her us them my your his its our their mine yours hers ours theirs not no nor so such very can
    could will would shall should may might must about into over under again further once here there
    when where why how all any both each few more most other some only own same too s t don now""".split()
)

_LEXICON_CACHE: dict | None = None


def _load_lexicon() -> dict:
    """Warriner valence/arousal norms, if a copy is present locally.

    Looks for `data/warriner.csv` with columns word,valence,arousal. If it is
    absent the semantic lexical features are NaN, never invented.
    """
    global _LEXICON_CACHE
    if _LEXICON_CACHE is not None:
        return _LEXICON_CACHE
    _LEXICON_CACHE = {}
    candidates = [
        Path(__file__).resolve().parents[1] / "data" / "warriner.csv",
        Path(__file__).resolve().parents[1] / "data" / "warriner_ratings.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                import pandas as pd

                # keep_default_na=False: the norms include the word "null", which pandas
                # would otherwise read as a missing value.
                frame = pd.read_csv(candidate, keep_default_na=False)
                columns = {c.lower(): c for c in frame.columns}
                word_col = columns.get("word") or columns.get("term")
                val_col = columns.get("valence") or columns.get("v")
                aro_col = columns.get("arousal") or columns.get("a")
                if word_col and val_col and aro_col:
                    for _, row in frame.iterrows():
                        _LEXICON_CACHE[str(row[word_col]).strip().lower()] = (
                            float(row[val_col]),
                            float(row[aro_col]),
                        )
            except Exception:
                pass
            break
    return _LEXICON_CACHE


def _empty() -> dict:
    # A list, not a set: the column order must be the same in every run and in the app.
    keys = [
        "n_words", "n_unique_words", "type_token_ratio", "mean_word_length", "long_word_rate",
        "function_word_rate", "punctuation_rate", "uppercase_rate", "exclamation_rate",
        "n_lines", "n_stanzas", "mean_line_words", "repeated_line_rate", "title_in_lyrics",
        "vader_compound", "vader_pos", "vader_neg", "vader_neu",
        "positive_word_rate", "negative_word_rate", "high_arousal_rate", "low_arousal_rate",
        "lex_valence_mean", "lex_arousal_mean",
    ]
    return {key: float("nan") for key in keys}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def lyric_features(path, title: str | None = None) -> dict:
    """Read one lyric file and return the feature dictionary."""
    out = _empty()
    if path is None:
        return out
    path = Path(path)
    if not path.is_file():
        return out
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return out
    if not text.strip():
        return out

    tokens = _tokens(text)
    n = len(tokens)

    out["n_words"] = float(n)
    out["n_unique_words"] = float(len(set(tokens)))
    out["type_token_ratio"] = float(len(set(tokens)) / n) if n else float("nan")
    out["mean_word_length"] = float(np.mean([len(t) for t in tokens])) if n else float("nan")
    out["long_word_rate"] = float(np.mean([len(t) >= 7 for t in tokens])) if n else float("nan")

    out["function_word_rate"] = float(sum(t in FUNCTION_WORDS for t in tokens) / n) if n else float("nan")
    out["punctuation_rate"] = float(len(re.findall(r"[^\w\s]", text)) / n) if n else float("nan")
    letters = [c for c in text if c.isalpha()]
    out["uppercase_rate"] = float(sum(c.isupper() for c in letters) / len(letters)) if letters else float("nan")

    lines = [line.strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    stanzas = [block for block in re.split(r"\n\s*\n", text) if block.strip()]
    out["n_lines"] = float(len(non_empty))
    out["n_stanzas"] = float(len(stanzas))
    out["exclamation_rate"] = float(text.count("!") / len(non_empty)) if non_empty else float("nan")
    out["mean_line_words"] = float(np.mean([len(_tokens(line)) for line in non_empty])) if non_empty else float("nan")

    seen: dict[str, int] = {}
    for line in non_empty:
        key = line.lower()
        seen[key] = seen.get(key, 0) + 1
    out["repeated_line_rate"] = float(sum(1 for c in seen.values() if c > 1) / len(non_empty)) if non_empty else float("nan")

    if title:
        out["title_in_lyrics"] = float(str(title).strip().lower() in text.lower())
    else:
        out["title_in_lyrics"] = 0.0

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        scores = SentimentIntensityAnalyzer().polarity_scores(" ".join(non_empty) if non_empty else text)
        out["vader_compound"] = float(scores["compound"])
        out["vader_pos"] = float(scores["pos"])
        out["vader_neg"] = float(scores["neg"])
        out["vader_neu"] = float(scores["neu"])
    except Exception:
        pass

    if n:
        out["positive_word_rate"] = float(sum(t in POSITIVE_WORDS for t in tokens) / n)
        out["negative_word_rate"] = float(sum(t in NEGATIVE_WORDS for t in tokens) / n)
        out["high_arousal_rate"] = float(sum(t in HIGH_AROUSAL_WORDS for t in tokens) / n)
        out["low_arousal_rate"] = float(sum(t in LOW_AROUSAL_WORDS for t in tokens) / n)

    lexicon = _load_lexicon()
    if lexicon:
        vals = [lexicon[t] for t in tokens if t in lexicon]
        if vals:
            out["lex_valence_mean"] = float(np.mean([v[0] for v in vals]))
            out["lex_arousal_mean"] = float(np.mean([v[1] for v in vals]))

    return out


def feature_names() -> list[str]:
    return list(_empty().keys())
