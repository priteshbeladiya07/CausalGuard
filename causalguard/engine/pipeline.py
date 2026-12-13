"""The shared estimation pipeline.

Both data worlds (the synthetic simulator and real logs) hand over the same
logged-data contract and get the same treatment:

    contract -> overlap gate -> estimators -> bootstrap intervals

Scoring against truth (synthetic) or against the other policy's observed click
rate (real logs) happens in the callers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .bootstrap import bootstrap_estimators, percentile_interval
from .diagnostics import overlap_diagnostics, propensity_sanity
from .estimators import ESTIMATOR_INFO, build_terms, build_terms_from_rows, point_estimates
from .reward_model import AdditiveModel, PerActionModel, cross_fit_blocks, cross_fit_predict, cross_fit_reduce

OPE_KEYS = ["dm", "ipw", "snipw", "dr", "dros"]


class ContractError(ValueError):
    """The logged data does not satisfy the shared contract."""


@dataclass
class LoggedData:
    """The shared logged-data contract: (context x, action a, reward r, propensity p(a|x))."""

    context: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    pscore: np.ndarray
    n_actions: int
    position: Optional[np.ndarray] = None
    n_positions: int = 1

    def __post_init__(self):
        self.action = np.asarray(self.action, dtype=int)
        self.reward = np.asarray(self.reward, dtype=float)
        self.pscore = np.asarray(self.pscore, dtype=float)
        if self.position is not None:
            self.position = np.asarray(self.position, dtype=int)

    @property
    def n(self) -> int:
        return len(self.reward)

    def validate(self) -> None:
        n = self.n
        if n == 0:
            raise ContractError("The log has no rounds.")
        if not (len(self.action) == len(self.pscore) == self.context.shape[0] == n):
            raise ContractError("Context, action, reward and propensity must have the same number of rounds.")
        if self.action.min() < 0 or self.action.max() >= self.n_actions:
            raise ContractError("Actions must be integers between 0 and n_actions - 1.")
        if not np.all(np.isfinite(self.reward)):
            raise ContractError("Some rewards are missing or not numbers.")
        problems = propensity_sanity(self.pscore)
        if problems:
            raise ContractError(" ".join(problems))


def _model_factory(data: LoggedData, model_kind: str):
    if model_kind == "additive":
        return lambda: AdditiveModel(data.n_actions, data.n_positions)  # noqa: E731
    return lambda: PerActionModel(data.n_actions)  # noqa: E731


def fit_reward_model(data: LoggedData, *, n_folds: int, rng: np.random.Generator,
                     model_kind: str = "per_action") -> np.ndarray:
    """Cross-fitted q_hat(x_i, a) for every action, aligned to each round's position."""
    factory = _model_factory(data, model_kind)
    if model_kind == "additive":
        position = data.position if data.position is not None else np.zeros(data.n, dtype=int)
        return cross_fit_predict(factory, data.context, data.action, data.reward,
                                 n_folds=n_folds, rng=rng, position=position)
    return cross_fit_predict(factory, data.context, data.action, data.reward, n_folds=n_folds, rng=rng)


def fit_reward_model_rows(data: LoggedData, target_table: np.ndarray, *, n_folds: int,
                          rng: np.random.Generator, model_kind: str = "per_action",
                          block_rows: int = 200_000):
    """Cross-fitted ``(q_hat(x_i, a_i), sum_a pi_e(a | position_i) q_hat(x_i, a))`` per round.

    The same model and the same folds as ``fit_reward_model``, for a policy that depends on the
    position only (``target_table`` is (n_positions, n_actions)). The predictions are reduced
    block by block, so the (n, n_actions) matrix is never held. This is the path real logs take.
    """
    factory = _model_factory(data, model_kind)
    position = data.position if data.position is not None else np.zeros(data.n, dtype=int)
    if model_kind == "additive":
        return cross_fit_reduce(factory, data.context, data.action, data.reward, target_table,
                                n_folds=n_folds, rng=rng, position=position, block_rows=block_rows)
    q_logged, dm = np.empty(data.n), np.empty(data.n)
    # The per-action model takes no position, so only the policy lookup uses it.
    for rows, pred in cross_fit_blocks(factory, data.context, data.action, data.reward, n_folds=n_folds,
                                       rng=rng, block_rows=block_rows):
        q_logged[rows] = pred[np.arange(len(rows)), data.action[rows]]
        dm[rows] = np.sum(target_table[position[rows]] * pred, axis=1)
    return q_logged, dm


def estimate_points(data: LoggedData, target_probs: np.ndarray, q_hat: np.ndarray,
                    clip: Optional[float]) -> Dict[str, float]:
    """Point estimates only. Cheap enough to score many candidate policies."""
    terms, _ = build_terms(reward=data.reward, action=data.action, pscore=data.pscore,
                           target_probs=target_probs, q_hat=q_hat, clip=clip)
    return point_estimates(terms)


def evaluate_target(data: LoggedData, target_probs: np.ndarray, q_hat: np.ndarray, *,
                    clip: Optional[float], n_bootstrap: int, ci_level: float,
                    rng: np.random.Generator, logging_probs: Optional[np.ndarray] = None) -> dict:
    """Run the gate, the five off-policy estimators and their bootstrap intervals."""
    terms, meta = build_terms(reward=data.reward, action=data.action, pscore=data.pscore,
                              target_probs=target_probs, q_hat=q_hat, clip=clip)
    diagnostics = overlap_diagnostics(
        weights=meta["weights"], pscore=data.pscore, clip=meta["clip"], target_probs=target_probs,
        logging_probs=logging_probs, action=data.action, n_actions=data.n_actions, reward=data.reward,
    )
    return _assemble(terms, meta, diagnostics, n_bootstrap, ci_level, rng)


def evaluate_rows(data: LoggedData, target_table: np.ndarray, q_logged: np.ndarray, dm: np.ndarray, *,
                  clip: Optional[float], n_bootstrap: int, ci_level: float,
                  rng: np.random.Generator) -> dict:
    """``evaluate_target`` for a position-only policy, from per-round summaries.

    ``target_table`` is (n_positions, n_actions); ``q_logged`` and ``dm`` come from
    ``fit_reward_model_rows``. Gives the same numbers as the matrix form.
    """
    position = data.position if data.position is not None else np.zeros(data.n, dtype=int)
    terms, meta = build_terms_from_rows(reward=data.reward, pscore=data.pscore,
                                        target_prob_logged=target_table[position, data.action],
                                        q_logged=q_logged, dm=dm, clip=clip)
    # Only the logged action's propensity is recorded, so support is judged by asking how much
    # of the new policy's choice falls on actions that never appear in the log.
    seen = np.zeros(data.n_actions, dtype=bool)
    seen[np.unique(data.action)] = True
    share = np.bincount(position, minlength=target_table.shape[0]) / data.n
    unsupported = float(share @ target_table[:, ~seen].sum(axis=1)) if (~seen).any() else 0.0
    diagnostics = overlap_diagnostics(weights=meta["weights"], pscore=data.pscore, clip=meta["clip"],
                                      unsupported_mass=unsupported, support_basis="actions_observed",
                                      reward=data.reward)
    return _assemble(terms, meta, diagnostics, n_bootstrap, ci_level, rng)


def _assemble(terms: Dict[str, np.ndarray], meta: dict, diagnostics: dict, n_bootstrap: int,
              ci_level: float, rng: np.random.Generator) -> dict:
    """Point estimates, bootstrap intervals and paired lift intervals for every estimator."""
    values = point_estimates(terms)
    replicates = bootstrap_estimators(terms, n_bootstrap, rng) if n_bootstrap > 0 else None

    logged = {"value": values["logged"], "low": None, "high": None, "se": None}
    if replicates is not None:
        ci = percentile_interval(replicates["logged"], ci_level)
        if ci:
            logged.update(ci)

    estimates: List[dict] = []
    for key in OPE_KEYS:
        info = ESTIMATOR_INFO[key]
        row = {
            "key": key, "label": info["label"], "short": info["short"], "family": info["family"],
            "value": values[key], "low": None, "high": None, "se": None,
            "lift": values[key] - values["logged"], "lift_low": None, "lift_high": None,
        }
        if replicates is not None:
            ci = percentile_interval(replicates[key], ci_level)
            if ci:
                row.update(ci)
            # Paired: the same resample feeds the estimate and the logged average.
            lift_ci = percentile_interval(replicates[key] - replicates["logged"], ci_level)
            if lift_ci:
                row.update({"lift_low": lift_ci["low"], "lift_high": lift_ci["high"]})
        estimates.append(row)

    return {
        "estimates": estimates,
        "logged_average": logged,
        "diagnostics": diagnostics,
        "shrinkage_lambda": meta["shrinkage_lambda"],
        "clip": meta["clip"],
        "_replicates": replicates,
        "_terms": terms,
        "_meta": meta,
    }


def pooled_estimate(round_terms: List[Dict[str, np.ndarray]], *, n_bootstrap: int, ci_level: float,
                    rng: np.random.Generator, scheme: str = "within_blocks") -> dict:
    """One estimate from several refit rounds together, with an interval that respects the rounds.

    ``round_terms`` holds each round's per-round terms (from ``build_terms``), computed with
    that round's own propensities and reward model. Stacking them estimates the new policy's
    value averaged over every logged round. Each refit round is a block: by default the
    bootstrap resamples rounds inside their own block (``scheme="within_blocks"``), because
    which policy logged which block is known, not random. See ``bootstrap.BLOCK_SCHEMES``.
    """
    keys = round_terms[0].keys()
    terms = {k: np.concatenate([t[k] for t in round_terms]) for k in keys}
    blocks = np.concatenate([np.full(len(t["logged"]), i) for i, t in enumerate(round_terms)])
    values = point_estimates(terms)
    replicates = bootstrap_estimators(terms, n_bootstrap, rng, blocks=blocks, scheme=scheme)
    rows = []
    for key in ["logged"] + OPE_KEYS:
        row = {"key": key, "value": values[key], "low": None, "high": None, "se": None}
        ci = percentile_interval(replicates[key], ci_level)
        if ci:
            row.update(ci)
        rows.append(row)
    return {"scheme": scheme, "n": int(len(blocks)), "n_blocks": len(round_terms), "estimates": rows}
