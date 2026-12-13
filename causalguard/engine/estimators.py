"""Off-policy estimators.

Notation, for logged rounds i = 1..n:
    r_i      observed reward
    a_i      logged action, chosen by the logging policy with propensity p_i
    pi_e     the policy being evaluated; w_i = pi_e(a_i | x_i) / p_i
    q_hat    reward model, cross-fitted

The definitions follow the Open Bandit Pipeline (obp):

    DM      mean_i  sum_a pi_e(a|x_i) q_hat(x_i, a)
    IPW     mean_i  min(w_i, clip) r_i                      (clip = sqrt(n) unless set; see resolve_clip)
    SNIPW   sum_i w_i r_i / sum_i w_i
    DR      mean_i  [ DM_i + min(w_i, clip) (r_i - q_hat(x_i, a_i)) ]
    DRos    mean_i  [ DM_i + (lam w_i / (w_i^2 + lam)) (r_i - q_hat(x_i, a_i)) ]

Every estimator is expressed through per-round terms so that the bootstrap can
resample rounds once and reuse the draw for all of them.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t

ESTIMATOR_ORDER: List[str] = ["naive", "dm", "ipw", "snipw", "dr", "dros"]

ESTIMATOR_INFO: Dict[str, dict] = {
    "naive": {
        "label": "Naive before/after", "short": "Naive", "family": "Baselines",
        "summary": "Compares average reward after the change with average reward before it.",
    },
    "dm": {
        "label": "Direct method", "short": "DM", "family": "Baselines",
        "summary": "Predicts every action's reward with a logistic model and averages under the new policy.",
    },
    "ipw": {
        "label": "Inverse propensity weighting", "short": "IPW", "family": "Weighting",
        "summary": "Reweights logged rewards by how much more often the new policy would take the logged action.",
    },
    "snipw": {
        "label": "Self-normalized IPW", "short": "SNIPW", "family": "Weighting",
        "summary": "IPW divided by the sum of weights, which trades a little bias for much less variance.",
    },
    "dr": {
        "label": "Doubly robust", "short": "DR", "family": "Robust estimators",
        "summary": "Direct method plus a weighted correction; right if either the model or the propensities are.",
    },
    "dros": {
        "label": "DR with shrinkage", "short": "DRos", "family": "Robust estimators",
        "summary": "Doubly robust with large weights shrunk; the amount of shrinkage is chosen by SLOPE.",
    },
}

# Candidate shrinkage levels. At lambda = 100 a weight of 1 is left almost untouched (0.99)
# while no weight can exceed 5, so the smallest candidate is a tempered DR, not the direct method.
SHRINKAGE_GRID: Tuple[float, ...] = (100.0, 300.0, 1e3, 3e3, 1e4, np.inf)


# The setting value that asks for the clipping threshold to be chosen from the size of the log.
AUTO_CLIP = 0.0


def resolve_clip(clip: Optional[float], n: int) -> Optional[float]:
    """The clipping threshold actually applied to IPW and DR weights.

    ``None`` means no clipping. ``0`` (the default setting) means the square root of the
    number of logged rounds, the truncation rule of Ionides (2008): the cap grows with the
    log, so the bias from capping shrinks as data accumulates, while no single round can add
    more than max(reward) / sqrt(n) to an IPW estimate (on a rare-reward log that can still be
    more than the estimate itself). A fixed cap such as 20 keeps a bias that
    does not shrink; on this project's closed loop it pulled the doubly robust interval's
    coverage under 90% in late rounds. A value of 1 or more is used as given; anything else is refused.
    """
    if clip is None:
        return None
    clip = float(clip)
    if clip == 0:
        return float(np.sqrt(max(int(n), 1)))
    if not np.isfinite(clip) or clip < 1:
        # A cap under 1 would shrink ordinary weights, and a negative one or NaN means a caller's bug.
        raise ValueError(f"The weight cap must be None (no cap), 0 (the square root of the number of rounds) "
                         f"or at least 1; got {clip!r}.")
    return clip


def importance_weights(target_prob_logged: np.ndarray, pscore: np.ndarray) -> np.ndarray:
    return target_prob_logged / pscore


def shrinkage_weights(w: np.ndarray, lam: float) -> np.ndarray:
    """Optimistic shrinkage (Su et al., 2020): w -> lam * w / (w^2 + lam)."""
    if not np.isfinite(lam):
        return w
    return lam * w / (w ** 2 + lam)


def tune_shrinkage(reward, w, q_logged, dm_terms, candidates: Sequence[float] = SHRINKAGE_GRID,
                   delta: float = 0.05):
    """Choose the shrinkage level with SLOPE (Su, Srinath and Krishnamurthy, 2020).

    Candidates are ordered from the widest confidence interval (least shrinkage,
    least bias) to the narrowest. Walking
    down that order, a candidate is accepted while its interval still overlaps every
    interval accepted before it; the last accepted candidate wins. No bound on the
    bias is needed, which keeps the rule stable when a few weights are enormous.

    obp runs the same rule for its tuned estimators (``tuning_method="slope"``), with a
    narrower band: a one-sided t quantile at delta = 0.1, where this uses a two-sided one at
    ``delta`` = 0.05. The wider band accepts more shrinkage, so the two can pick different
    levels. ``delta=0.2`` gives obp's quantile and obp's choice (scripts/crosscheck_obp.py
    compares the two on the Open Bandit files).
    """
    n = len(reward)
    z = float(student_t.ppf(1.0 - delta / 2.0, max(n - 1, 1)))
    residual = reward - q_logged
    rows = []
    for lam in candidates:
        terms = dm_terms + shrinkage_weights(w, lam) * residual
        half_width = z * float(np.std(terms, ddof=1)) / np.sqrt(n) if n > 1 else 0.0
        rows.append((lam, float(terms.mean()), half_width))
    rows.sort(key=lambda row: -row[2])
    slope_constant = np.sqrt(6.0) - 1.0
    accepted = [rows[0]]
    for lam, theta, half_width in rows[1:]:
        if all(abs(prev_theta - theta) <= half_width + slope_constant * prev_width
               for _, prev_theta, prev_width in accepted):
            accepted.append((lam, theta, half_width))
        else:
            break
    table = [{"lambda": None if not np.isfinite(lam) else float(lam), "estimate": theta,
              "half_width": half_width} for lam, theta, half_width in rows]
    return accepted[-1][0], table


def build_terms(*, reward: np.ndarray, action: np.ndarray, pscore: np.ndarray, target_probs: np.ndarray,
                q_hat: np.ndarray, clip: Optional[float]) -> Tuple[Dict[str, np.ndarray], dict]:
    """Per-round contributions for every estimator, plus tuning metadata.

    ``target_probs`` and ``q_hat`` are (n, n_actions) and already aligned to each
    round (for position-aware logs, the caller selects the round's position).
    """
    rows = np.arange(len(reward))
    return build_terms_from_rows(
        reward=reward, pscore=pscore, target_prob_logged=target_probs[rows, action],
        q_logged=q_hat[rows, action], dm=np.sum(target_probs * q_hat, axis=1), clip=clip,
    )


def build_terms_from_rows(*, reward: np.ndarray, pscore: np.ndarray, target_prob_logged: np.ndarray,
                          q_logged: np.ndarray, dm: np.ndarray,
                          clip: Optional[float]) -> Tuple[Dict[str, np.ndarray], dict]:
    """The same terms from three per-round summaries instead of two (n, n_actions) matrices.

    ``target_prob_logged`` is pi_e(a_i | x_i), ``q_logged`` is q_hat(x_i, a_i) and ``dm`` is
    sum_a pi_e(a | x_i) q_hat(x_i, a). Large real logs are reduced to these in blocks, so a
    log with millions of rounds and many items never needs the full matrices in memory.
    """
    reward = np.asarray(reward, dtype=float)
    w = importance_weights(target_prob_logged, pscore)
    clip_value = np.inf if clip is None else resolve_clip(clip, len(reward))
    w_clipped = np.minimum(w, clip_value)
    residual = reward - q_logged
    lam, table = tune_shrinkage(reward, w, q_logged, dm)
    w_shrunk = shrinkage_weights(w, lam)
    terms = {
        "logged": reward,
        "dm": dm,
        "ipw": w_clipped * reward,
        "snipw_num": w * reward,
        "snipw_den": w,
        "dr": dm + w_clipped * residual,
        "dros": dm + w_shrunk * residual,
    }
    meta = {
        "weights": w,
        "residual": residual,
        "clip": None if not np.isfinite(clip_value) else clip_value,
        "shrinkage_lambda": None if not np.isfinite(lam) else float(lam),
        "shrinkage_table": table,
    }
    return terms, meta


def point_estimates(terms: Dict[str, np.ndarray]) -> Dict[str, float]:
    den = float(terms["snipw_den"].sum())
    return {
        "logged": float(terms["logged"].mean()),
        "dm": float(terms["dm"].mean()),
        "ipw": float(terms["ipw"].mean()),
        "snipw": float(terms["snipw_num"].sum() / den) if den > 0 else float("nan"),
        "dr": float(terms["dr"].mean()),
        "dros": float(terms["dros"].mean()),
    }
