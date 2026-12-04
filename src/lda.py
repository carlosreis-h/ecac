"""Linear discriminant analysis with a shrunk within-class covariance, for many columns.

LDA keeps the directions along which the class means are far apart relative to the
spread inside the classes. With p columns and fewer training songs than columns,
the within-class covariance Sw cannot be estimated, so it is shrunk towards a
multiple of the identity with the Ledoit-Wolf weight alpha (Lecture 10, rule 4):

    S = (1 - alpha) Sw + alpha mu I,      mu = trace(Sw) / p

The discriminant directions maximise  w' Sb w / w' S w,  where Sb is the scatter of
the C class means, of rank C - 1 (three directions for four quadrants). They are
S^-1 B q, for the eigenvectors q of the C x C matrix B' S^-1 B, where B holds the
class means minus the overall mean, weighted by the square root of each prior.

S^-1 is applied with the Woodbury identity through the n x n Gram matrix of the
centred training songs, so no p x p matrix is ever formed: the cost grows as
n^2 p instead of p^3. With 4480 columns and about 730 songs, one fit takes about a
second, where scikit-learn's eigen solver (which builds the 4480 x 4480 matrices)
took about a hundred.

This is the textbook regularised LDA: one pooled within-class covariance, shrunk
with the Ledoit-Wolf formula of sklearn.covariance.ledoit_wolf_shrinkage.
scikit-learn's eigen solver instead shrinks each class covariance separately, on
standardised columns, so the two estimators are close but not identical.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ShrunkLDA(BaseEstimator, TransformerMixin):
    """Regularised LDA as a transformer: X -> its first n_components discriminant coordinates."""

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        n, p = X.shape
        n_classes = len(self.classes_)
        priors = np.bincount(encoded, minlength=n_classes) / n
        means = np.vstack([X[encoded == c].mean(axis=0) for c in range(n_classes)])
        overall = priors @ means
        within = X - means[encoded]                         # each song minus its class mean

        # Ledoit-Wolf shrinkage of Sw = within' within / n, from the Gram matrix only.
        gram = within @ within.T                            # n x n
        squared_norms = np.einsum("ij,ij->i", within, within)
        trace = squared_norms.sum() / n                     # trace of Sw
        mu = trace / p
        delta_ = float((gram ** 2).sum()) / n ** 2          # squared Frobenius norm of Sw
        beta_ = float((squared_norms ** 2).sum())
        beta = (beta_ / n - delta_) / (p * n)
        delta = (delta_ - 2.0 * mu * trace + p * mu ** 2) / p
        beta = min(beta, delta)
        alpha = 0.0 if beta == 0 else beta / delta
        self.shrinkage_ = float(alpha)

        # S = a I + b within' within; S^-1 V by Woodbury.
        a = max(alpha * mu, 1e-10 * max(mu, 1e-12))
        b = (1.0 - alpha) / n
        small = a * np.eye(n) + b * gram

        def s_inverse(matrix):
            return (matrix - b * within.T @ np.linalg.solve(small, within @ matrix)) / a

        between = ((means - overall) * np.sqrt(priors)[:, None]).T     # p x C
        projected = s_inverse(between)                                  # S^-1 B
        core = between.T @ projected                                    # B' S^-1 B, C x C
        values, vectors = np.linalg.eigh((core + core.T) / 2)
        order = np.argsort(values)[::-1]
        k = self.n_components or n_classes - 1
        directions = projected @ vectors[:, order[:k]]                  # p x k

        # Unit spread inside the classes along each direction: w' S w = 1.
        s_directions = a * directions + b * within.T @ (within @ directions)
        directions = directions / np.sqrt(np.einsum("ij,ij->j", directions, s_directions))
        self.scalings_ = directions
        self.xbar_ = overall
        positive = np.clip(values[order], 0, None)
        self.explained_variance_ratio_ = positive[:k] / positive.sum() if positive.sum() > 0 else positive[:k]
        self.n_features_in_ = p
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.xbar_) @ self.scalings_
