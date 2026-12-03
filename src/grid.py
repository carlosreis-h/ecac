"""Build one cell of the Section 12 grid (and the Section 13 conditions).

A cell is a pipeline:
    imputer -> scaler -> treatment (select / PCA / LDA) -> [sampler] -> kNN

The imputer, scaler, selector, PCA/LDA and sampler are all fitted inside the
training part of each fold. The model is always kNN, as the brief requires.
"""

from __future__ import annotations

from typing import Literal

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import SEED
from evaluation import nested_cv

Treatment = Literal["selected", "pca", "lda"]


def build_sampler(name: str | None):
    """Return an imbalanced-learn sampler or None. Imported lazily."""
    if name is None or name == "none":
        return None
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    if name == "smote":
        return SMOTE(random_state=SEED, k_neighbors=5)
    if name == "rus":
        return RandomUnderSampler(random_state=SEED)
    if name == "ros":
        return RandomOverSampler(random_state=SEED)
    raise ValueError(f"unknown sampler: {name}")


def build_cell(treatment: Treatment, d: int, sampler: str | None = None):
    """One pipeline for a grid cell. d is the target dimension."""
    if treatment not in ("selected", "pca", "lda"):
        raise ValueError("treatment must be selected, pca or lda")
    if treatment == "lda" and d > 3:
        raise ValueError("LDA can produce at most C-1 = 3 dimensions with four classes")

    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if treatment == "selected":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=d)))
    elif treatment == "pca":
        steps.append(("reducer", PCA(n_components=d, random_state=SEED)))
    else:
        steps.append(("reducer", LinearDiscriminantAnalysis(n_components=d)))

    sampler_obj = build_sampler(sampler)
    if sampler_obj is None:
        steps.append(("kneighborsclassifier", KNeighborsClassifier()))
        return Pipeline(steps)

    from imblearn.pipeline import Pipeline as ImbPipeline

    steps.append(("sampler", sampler_obj))
    steps.append(("kneighborsclassifier", KNeighborsClassifier()))
    return ImbPipeline(steps)


def run_cell(
    X,
    y,
    groups,
    treatment: Treatment,
    d: int,
    scheme: str = "artist",
    sampler: str | None = None,
    n_splits: int = 5,
    n_jobs: int = -1,
):
    """Run nested CV for one cell and return (folds, summary, oof)."""
    pipe = build_cell(treatment, d, sampler=sampler)
    return nested_cv(
        pipe,
        X,
        y,
        groups=groups,
        scheme=scheme,
        n_splits=n_splits,
        n_jobs=n_jobs,
    )
