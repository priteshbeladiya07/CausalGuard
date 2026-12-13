"""Reward models q_hat(x, a) used by the direct method and the doubly robust estimators.

Two shapes are provided:

* ``PerActionModel``  - one regularised logistic regression per action (context and
  action interact freely). Used in the synthetic world, where actions are few.
* ``AdditiveModel``   - one model with a shared context effect plus an action effect
  and a position effect. Used on real logs with many items, where per-item models
  would be starved of clicks. This mirrors obp's default regression model.

Binary rewards use logistic regression (scikit-learn); anything else falls back to ridge.
"""
from __future__ import annotations

import warnings
from typing import Callable, Optional

import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge


def is_binary(reward: np.ndarray) -> bool:
    values = np.unique(reward)
    return bool(np.all(np.isin(values, (0.0, 1.0))))


def _smoothed_rate(reward: np.ndarray, prior: float) -> float:
    """Shrunk mean, safe for empty or single-class slices."""
    return float((reward.sum() + 2.0 * prior) / (len(reward) + 2.0))


class PerActionModel:
    """Independent model per action: q_hat(x, a) = sigmoid(b_a + w_a . x)."""

    def __init__(self, n_actions: int, C: float = 1.0, max_iter: int = 300):
        self.n_actions = n_actions
        self.C = C
        self.max_iter = max_iter
        self.coef = None
        self.intercept = None
        self.binary = True
        self.fitted_actions = 0

    def fit(self, x: np.ndarray, action: np.ndarray, reward: np.ndarray) -> "PerActionModel":
        k, d = self.n_actions, x.shape[1]
        self.binary = is_binary(reward)
        self.coef = np.zeros((k, d))
        self.intercept = np.zeros(k)
        prior = float(np.clip(reward.mean() if len(reward) else 0.5, 1e-4, 1 - 1e-4)) if self.binary else float(
            reward.mean() if len(reward) else 0.0)
        self.fitted_actions = 0
        for a in range(k):
            rows = action == a
            n_a = int(rows.sum())
            r_a = reward[rows]
            if self.binary:
                if d > 0 and n_a >= max(10, d + 2) and 0 < r_a.sum() < n_a:
                    model = LogisticRegression(C=self.C, max_iter=self.max_iter)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        model.fit(x[rows], r_a)
                    self.coef[a] = model.coef_[0]
                    self.intercept[a] = model.intercept_[0]
                    self.fitted_actions += 1
                else:
                    self.intercept[a] = logit(np.clip(_smoothed_rate(r_a, prior), 1e-4, 1 - 1e-4))
            else:
                if d > 0 and n_a >= max(10, d + 2):
                    model = Ridge(alpha=1.0 / self.C).fit(x[rows], r_a)
                    self.coef[a] = model.coef_
                    self.intercept[a] = model.intercept_
                    self.fitted_actions += 1
                else:
                    self.intercept[a] = r_a.mean() if n_a else prior
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.intercept[None, :] + x @ self.coef.T

    def predict_all(self, x: np.ndarray, position: Optional[np.ndarray] = None) -> np.ndarray:
        s = self.scores(x)
        return expit(s) if self.binary else s


class AdditiveModel:
    """Shared context effect + action effect + position effect."""

    def __init__(self, n_actions: int, n_positions: int = 1, C: float = 1.0, max_iter: int = 300):
        self.n_actions = n_actions
        self.n_positions = max(1, n_positions)
        self.C = C
        self.max_iter = max_iter
        self.binary = True
        self.constant = None

    def _design(self, x, action, position):
        n = x.shape[0]
        rows = np.arange(n)
        a_hot = sparse.csr_matrix((np.ones(n), (rows, action)), shape=(n, self.n_actions))
        parts = [sparse.csr_matrix(x), a_hot]
        if self.n_positions > 1:
            parts.append(sparse.csr_matrix((np.ones(n), (rows, position)), shape=(n, self.n_positions)))
        return sparse.hstack(parts, format="csr")

    def fit(self, x, action, reward, position=None) -> "AdditiveModel":
        if position is None:
            position = np.zeros(len(action), dtype=int)
        self.binary = is_binary(reward)
        self.d = x.shape[1]
        if self.binary and not (0 < reward.sum() < len(reward)):
            self.constant = float(np.clip(_smoothed_rate(reward, 0.5), 1e-6, 1 - 1e-6))
            return self
        self.constant = None
        design = self._design(x, action, position)
        if self.binary:
            model = LogisticRegression(C=self.C, max_iter=self.max_iter)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(design, reward)
            coef, intercept = model.coef_[0], float(model.intercept_[0])
        else:
            model = Ridge(alpha=1.0 / self.C).fit(design, reward)
            coef, intercept = model.coef_, float(model.intercept_)
        self.coef_x = coef[: self.d]
        self.coef_action = coef[self.d: self.d + self.n_actions]
        self.coef_position = coef[self.d + self.n_actions:] if self.n_positions > 1 else np.zeros(1)
        self.intercept = intercept
        return self

    def predict_all(self, x, position=None) -> np.ndarray:
        n = x.shape[0]
        if self.constant is not None:
            return np.full((n, self.n_actions), self.constant)
        if position is None:
            position = np.zeros(n, dtype=int)
        base = self.intercept + np.asarray(x @ self.coef_x).ravel()
        if self.n_positions > 1:
            base = base + self.coef_position[position]
        s = base[:, None] + self.coef_action[None, :]
        return expit(s) if self.binary else s


def cross_fit_blocks(factory: Callable[[], object], x, action, reward, *, n_folds: int,
                     rng: np.random.Generator, position=None, block_rows: Optional[int] = None):
    """Yield ``(rows, predictions)`` so that every round is predicted exactly once, out of fold.

    ``rows`` are row indices and ``predictions`` is the matching (len(rows), n_actions) block of
    q_hat. Each round is predicted by a model that never saw it, which keeps the doubly robust
    correction honest. ``n_folds <= 1`` fits once on everything. ``block_rows`` caps how many
    rounds are predicted at a time, so the caller can reduce each block and let it go.
    """
    n = x.shape[0]

    def fit(rows):
        model = factory()
        if position is None:
            model.fit(x[rows], action[rows], reward[rows])
        else:
            model.fit(x[rows], action[rows], reward[rows], position[rows])
        return model

    def predict(model, rows):
        step = len(rows) if not block_rows else int(block_rows)
        for start in range(0, len(rows), max(step, 1)):
            part = rows[start:start + step]
            yield part, model.predict_all(x[part], None if position is None else position[part])

    if n_folds <= 1 or n < 2 * n_folds:
        yield from predict(fit(slice(None)), np.arange(n))
        return
    fold = rng.permutation(n) % n_folds
    for f in range(n_folds):
        model = fit(fold != f)
        yield from predict(model, np.nonzero(fold == f)[0])


def cross_fit_predict(factory: Callable[[], object], x, action, reward, *, n_folds: int,
                      rng: np.random.Generator, position=None) -> np.ndarray:
    """Out-of-fold predictions of q_hat(x_i, a) for every action, as one (n, n_actions) matrix."""
    out = None
    for rows, pred in cross_fit_blocks(factory, x, action, reward, n_folds=n_folds, rng=rng, position=position):
        if out is None:
            out = np.empty((x.shape[0], pred.shape[1]))
        out[rows] = pred
    return out


def cross_fit_reduce(factory: Callable[[], object], x, action, reward, target_table: np.ndarray, *,
                     n_folds: int, rng: np.random.Generator, position=None,
                     block_rows: int = 200_000):
    """Out-of-fold ``(q_hat(x_i, a_i), sum_a pi_e(a | position_i) q_hat(x_i, a))`` for every round.

    For a policy that depends on the position only, ``target_table`` is (n_positions, n_actions).
    The (n, n_actions) prediction matrix is only ever held one block at a time, which is what
    lets a log with millions of rounds and dozens of items fit in memory.
    """
    n = x.shape[0]
    q_logged, dm = np.empty(n), np.empty(n)
    for rows, pred in cross_fit_blocks(factory, x, action, reward, n_folds=n_folds, rng=rng,
                                       position=position, block_rows=block_rows):
        pi = target_table[position[rows]] if position is not None else target_table[np.zeros(len(rows), dtype=int)]
        q_logged[rows] = pred[np.arange(len(rows)), action[rows]]
        dm[rows] = np.sum(pi * pred, axis=1)
    return q_logged, dm
