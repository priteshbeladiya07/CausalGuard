"""Decision policies: maps from context to a probability over actions."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .world import HIDDEN_VALUES, World


def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Policy:
    """Base class. ``probs`` returns an (n, n_actions) matrix whose rows sum to one."""

    label = "policy"
    uses_hidden = False

    def probs(self, x: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def observable_probs(self, x: np.ndarray) -> np.ndarray:
        """P(a | x): what an analyst who only sees x can know about this policy."""
        return self.probs(x, None)

    def describe(self, x: np.ndarray, u: Optional[np.ndarray] = None) -> dict:
        p = self.probs(x, u)
        entropy = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
        return {
            "label": self.label,
            "mean_top_probability": float(p.max(axis=1).mean()),
            "effective_actions": float(np.exp(entropy).mean()),
            "min_probability": float(p.min()),
        }


class UniformPolicy(Policy):
    def __init__(self, n_actions: int, label: str = "Uniform random"):
        self.n_actions = n_actions
        self.label = label

    def probs(self, x, u=None):
        return np.full((x.shape[0], self.n_actions), 1.0 / self.n_actions)


class SoftmaxLinearPolicy(Policy):
    """pi(a | x, u) = (1 - eps) * softmax(beta * score(x, a) + tilt * h_a * u) + eps / K.

    ``score = bias_a + w_a . x``. ``beta`` is the greediness: 0 is uniform, large
    values pick the top-scoring action. ``tilt`` is how hard the hidden feature
    ``u`` (+1 or -1) pushes the choice towards the actions it favours.
    """

    def __init__(self, weights, bias, beta: float, epsilon: float = 0.0, hidden_loading=None,
                 hidden_strength: float = 0.0, label: str = "Softmax policy"):
        self.weights = np.asarray(weights, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.hidden_loading = None if hidden_loading is None else np.asarray(hidden_loading, dtype=float)
        self.hidden_strength = float(hidden_strength) if hidden_loading is not None else 0.0
        self.uses_hidden = self.hidden_strength != 0.0
        self.n_actions = self.weights.shape[0]
        self.label = label

    def scores(self, x):
        return self.bias[None, :] + x @ self.weights.T

    def _mix(self, p):
        if self.epsilon:
            p = (1.0 - self.epsilon) * p + self.epsilon / self.n_actions
        return p

    def probs(self, x, u=None):
        if self.uses_hidden and u is None:
            return self.observable_probs(x)
        z = self.beta * self.scores(x)
        if self.uses_hidden:
            z = z + self.hidden_strength * u[:, None] * self.hidden_loading[None, :]
        return self._mix(softmax(z))

    def observable_probs(self, x):
        z = self.beta * self.scores(x)
        if not self.uses_hidden:
            return self._mix(softmax(z))
        tilt = self.hidden_strength * self.hidden_loading[None, :]
        return self._mix(sum(softmax(z + value * tilt) for value in HIDDEN_VALUES) / len(HIDDEN_VALUES))


def model_policy(world: World, *, noise: float, beta: float, epsilon: float, rng: np.random.Generator,
                 hidden_strength: float = 0.0, label: str = "Model policy") -> SoftmaxLinearPolicy:
    """A policy that scores actions with an imperfect copy of the true linear effects.

    ``noise=0`` knows the true action effects; ``noise=1`` has as much error as signal.
    """
    k, d = world.theta.shape
    scale = world.spec.reward_scale / np.sqrt(d)
    weights = world.theta + noise * rng.normal(0.0, scale, size=(k, d))
    bias = world.bias + noise * rng.normal(0.0, 0.25, size=k)
    return SoftmaxLinearPolicy(
        weights, bias, beta, epsilon,
        hidden_loading=world.hidden_loading if hidden_strength else None,
        hidden_strength=hidden_strength, label=label,
    )


def oracle_family(world: World, betas) -> list:
    """Softmax policies over the true action effects, one per greediness value.

    Their true values are ordered by ``beta``, which makes them a clean test of
    whether an estimator ranks candidate policies correctly.
    """
    out = []
    for beta in betas:
        if beta == 0:
            out.append(UniformPolicy(world.spec.n_actions, label="Uniform random"))
        else:
            sign = "+" if beta > 0 else "−"
            out.append(SoftmaxLinearPolicy(world.theta, world.bias, beta,
                                           label=f"Oracle softmax (β = {sign}{abs(beta):g})"))
    return out
