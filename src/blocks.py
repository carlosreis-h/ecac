"""A transformer that imputes, standardises and weights blocks of columns.

Joining two representations lets the larger one dominate the distance and the
variance PCA sees (brief, 12.4): a block of p standardised columns contributes p
units of variance. Dividing each standardised block by sqrt(p) gives every block
the same total variance, 1, whatever its width (Lecture 9, rule 6).

Everything is estimated in `fit`, on the training rows it is given, and reused
unchanged in `transform`: inside cross-validation that means inside the fold, and
in the application it means the values stored in model.joblib. It is a named
class, not a lambda, so that joblib can store it.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class BlockScaler(BaseEstimator, TransformerMixin):
    """Median imputation, standardisation and equal-variance weighting, per block.

    blocks: list of lists of column positions. None means one block holding every
    column, with weight 1 (plain imputation and standardisation).
    """

    def __init__(self, blocks=None, weighted: bool = True):
        self.blocks = blocks
        self.weighted = weighted

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.median_ = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)   # a column empty in this fold
        filled = np.where(np.isnan(X), self.median_, X)
        self.mean_ = filled.mean(axis=0)
        sd = filled.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        weights = np.ones(X.shape[1])
        if self.blocks is not None and self.weighted:
            for columns in self.blocks:
                weights[list(columns)] = 1.0 / np.sqrt(len(columns))
        self.weight_ = weights
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        filled = np.where(np.isnan(X), self.median_, X)
        return (filled - self.mean_) / self.scale_ * self.weight_


def block_positions(columns, block_of) -> list[list[int]]:
    """Group column positions by block name; block_of maps a column name to its block."""
    out: dict[str, list[int]] = {}
    for position, column in enumerate(columns):
        out.setdefault(block_of(column), []).append(position)
    return list(out.values())
