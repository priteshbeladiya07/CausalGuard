"""The closed-loop synthetic world.

A contextual bandit simulator in the spirit of the Open Bandit Pipeline's
synthetic generator (logistic rewards, softmax logging policy), extended with
the three things the abstract asks for:

* **context drift**  - the context mean moves a fixed step each deployment period;
* **policy refit**   - the deployed policy is periodically refit on its own logs;
* **a hidden feature** - an unobserved coin flip (+1 or -1) that can drive both the
  logging policy's choice and the reward (the planted confounder).

Because the reward function is known, the value of *any* policy on *any* set of
contexts is computed exactly, which is what lets every estimate be scored
against the true counterfactual.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import expit

# The hidden feature takes these two values with equal probability, so integrating it
# out is an exact two-point average.
HIDDEN_VALUES = (-1.0, 1.0)


@dataclass(frozen=True)
class WorldSpec:
    """Structural parameters of the simulated environment."""

    n_actions: int = 6
    dim_context: int = 5
    reward_scale: float = 1.0      # spread of action-specific effects (how much the right action matters)
    base_logit: float = 0.55       # baseline reward level on the logit scale
    nonlinearity: float = 0.8      # strength of a term the logistic reward model cannot represent
    drift_lift: float = 1.4        # how strongly the drift direction raises reward for every action
    confounding: float = 0.0       # effect of the hidden feature on reward (kappa)
    seed: int = 0


class World:
    """Draws the fixed structure of one environment and answers exact questions about it."""

    def __init__(self, spec: WorldSpec):
        self.spec = spec
        k, d = spec.n_actions, spec.dim_context
        rng = np.random.default_rng([int(spec.seed), 7001])
        self.theta = rng.normal(0.0, spec.reward_scale / np.sqrt(d), size=(k, d))
        self.bias = rng.normal(0.0, 0.25, size=k)
        v = rng.normal(size=d)
        self.drift_direction = v / np.linalg.norm(v)
        # Remove any accidental alignment between the action-specific effects and the
        # drift direction, so that drift changes the *level* of reward for every action
        # without quietly changing which action is best.
        self.theta = self.theta - np.outer(self.theta @ self.drift_direction, self.drift_direction)
        m = rng.normal(size=k)
        self.nonlinear_loading = (m - m.mean()) / (m.std() + 1e-12)
        # Half the actions pay more when the hidden feature is +1, the other half when it is -1.
        self.hidden_loading = rng.permutation(np.where(np.arange(k) % 2 == 0, 1.0, -1.0))

    # ------------------------------------------------------------------ sampling
    def sample_contexts(self, n: int, period: int, drift: float, rng: np.random.Generator):
        """Observed contexts for one deployment period, plus the hidden feature."""
        d = self.spec.dim_context
        x = rng.normal(size=(n, d)) + period * drift * self.drift_direction
        u = rng.choice(HIDDEN_VALUES, size=n)
        return x, u

    # ------------------------------------------------------------------ rewards
    def linear_scores(self, x: np.ndarray) -> np.ndarray:
        """The part of the reward logit a linear model in (x, action) can learn."""
        common = self.spec.base_logit + self.spec.drift_lift * (x @ self.drift_direction)
        return common[:, None] + self.bias[None, :] + x @ self.theta.T

    def logits(self, x: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        z = self.linear_scores(x)
        if self.spec.nonlinearity and x.shape[1] >= 2:
            z = z + self.spec.nonlinearity * (x[:, 0] * x[:, 1])[:, None] * self.nonlinear_loading[None, :]
        if self.spec.confounding and u is not None:
            z = z + self.spec.confounding * u[:, None] * self.hidden_loading[None, :]
        return z

    def expected_reward(self, x: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        """E[r | x, u, a] for every action, shape (n, n_actions).

        With ``u=None`` the hidden feature is integrated out, giving E[r | x, a].
        """
        if u is not None or not self.spec.confounding:
            return expit(self.logits(x, u))
        base = self.logits(x, None)
        shift = self.spec.confounding * self.hidden_loading[None, :]
        return 0.5 * (expit(base + shift) + expit(base - shift))

    def policy_value(self, probs: np.ndarray, x: np.ndarray, u: Optional[np.ndarray] = None) -> float:
        """Exact value of a policy on these contexts: mean_i sum_a pi(a|x_i) q(x_i, a)."""
        q = self.expected_reward(x, u)
        return float(np.mean(np.sum(probs * q, axis=1)))
