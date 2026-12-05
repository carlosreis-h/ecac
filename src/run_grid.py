"""Experiments 3 and 4 (Section 12): one grid of representation against treatment.

Every cell is a condition: a pipeline

    BlockScaler (impute, standardise, weight each block) -> treatment -> kNN

scored by nested artist-disjoint cross-validation on the 910 fitting songs, with
the hyperparameters of kNN chosen inside every fold on the project grid. The
treatment is fitted inside the fold too:

    selected   SelectKBest with the ANOVA F statistic, k = d (the filter of 11.3)
    PCA        PCA with d components
    LDA        regularised LDA (src/lda.py), 3 components (C - 1): the pooled
               within-class covariance shrunk with the Ledoit-Wolf weight, because
               the features outnumber the songs; solved in the span of the training
               songs, so a fit takes seconds instead of minutes

Fitted transformers are cached between the hyperparameter settings of one fold
(joblib Memory), so the scaler, the selection and the reduction are fitted once
per fold and not once per k.

Run:  python src/run_grid.py            (skips cells already in the log)
      python src/run_grid.py --force
"""

from __future__ import annotations

import argparse
import atexit
import shutil
import tempfile
import warnings

import numpy as np
from joblib import Memory
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

import data
import experiments
from blocks import BlockScaler, block_positions
from config import SEED
from lda import ShrunkLDA

REPRESENTATIONS = ("engineered", "learned", "both")
TREATMENTS = ("selected", "PCA", "LDA")
DIMENSIONS = (3, 8, 16, 32)
EXPERIMENT = "E3/E4 grid"
CACHE = Memory(location=tempfile.mkdtemp(prefix="ecac_grid_"), verbose=0)
# The cache holds fitted transformers of one process only (several GB for the learned cells):
# removed when the process ends, or every notebook run would leave its own copy in the temp folder.
atexit.register(shutil.rmtree, CACHE.location, ignore_errors=True)


def cell_pipeline(positions, treatment: str, d: int, weighted: bool = True, cache: bool = True) -> Pipeline:
    steps = [("blocks", BlockScaler(blocks=positions, weighted=weighted))]
    if treatment == "selected":
        steps.append(("reduce", SelectKBest(f_classif, k=d)))
    elif treatment == "PCA":
        steps.append(("reduce", PCA(n_components=d, random_state=SEED)))
    elif treatment == "LDA":
        if d != 3:
            raise ValueError("LDA gives at most C - 1 = 3 dimensions with four classes")
        steps.append(("reduce", ShrunkLDA(n_components=3)))
    else:
        raise ValueError(treatment)
    steps.append(("kneighborsclassifier", KNeighborsClassifier()))
    return Pipeline(steps, memory=CACHE if cache else None)


def condition_name(representation: str, treatment: str, d: int) -> str:
    return f"{representation} | {treatment} | d={d}"


def load(representation: str, domains=("audio", "lyrics", "covers", "metadata")):
    rows = data.fit_songs()
    frame = data.representation(representation, rows["Audio_Song"], domains=domains)
    positions = block_positions(frame.columns, lambda c: c.split("__")[0])
    return frame.to_numpy(), data.labels(rows), data.groups(rows), positions, list(frame.columns)


def run_grid(force: bool = False, representations=REPRESENTATIONS, dimensions=DIMENSIONS) -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)       # F statistic of a constant column
    warnings.filterwarnings("ignore", category=UserWarning)
    log = experiments.read_log()
    done = set(log.loc[log["experiment"] == EXPERIMENT, "condition"]) if len(log) else set()
    for representation in representations:
        X, y, groups, positions, columns = load(representation)
        for treatment in TREATMENTS:
            for d in ((3,) if treatment == "LDA" else dimensions):
                name = condition_name(representation, treatment, d)
                if name in done and not force:
                    continue
                result = experiments.run_condition(EXPERIMENT, name, cell_pipeline(positions, treatment, d),
                                                   X, y, groups=groups, scheme="artist",
                                                   notes=f"{X.shape[1]} columns in {len(positions)} blocks")
                print(f"{name:32s} macro F1 {result['f1_macro_mean']:.3f} ± {result['f1_macro_sd']:.3f}  "
                      f"k {result['k_per_fold']}  {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    run_grid(force=parser.parse_args().force)
