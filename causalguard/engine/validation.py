"""Statistics for judging the engine itself: are its intervals honest, does its flag predict failure?

Everything here takes plain arrays, so the benchmark tool and the offline validation script
(``scripts/run_validation.py``) report the same quantities the same way.

Two rules run through this module:

* a rate measured on a finite number of evaluations is reported with an exact
  (Clopper-Pearson) interval, never as a bare percentage;
* a threshold is chosen on one set of seeds and scored on another.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta, rankdata


# ------------------------------------------------------------------------------ rates
def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> Tuple[float, float]:
    """Exact binomial interval for a proportion."""
    successes, trials = int(successes), int(trials)
    if successes < 0 or successes > max(trials, 0):
        raise ValueError(f"{successes} successes in {trials} trials is not a count.")
    if trials <= 0:
        return (0.0, 1.0)
    alpha = 1.0 - level
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    high = 1.0 if successes == trials else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    return (low, high)


def rate(flags: Sequence[bool], level: float = 0.95) -> dict:
    """A proportion with its count and exact interval."""
    flags = np.asarray(list(flags), dtype=bool)
    k, n = int(flags.sum()), int(flags.size)
    low, high = clopper_pearson(k, n, level)
    return {"rate": (k / n) if n else None, "k": k, "n": n, "low": low, "high": high}


def group_bootstrap(groups: np.ndarray, statistic: Callable[[np.ndarray], float], *, n_boot: int = 2000,
                    rng: Optional[np.random.Generator] = None, level: float = 0.95) -> dict:
    """Interval for any statistic of the evaluations, resampling whole seeds.

    ``groups`` gives each evaluation's seed and ``statistic`` maps an index array to a number.
    Evaluations that share a seed share a simulated world, so the seed is the independent unit.
    """
    rng = rng or np.random.default_rng(0)
    labels, code = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.nonzero(code == g)[0] for g in range(len(labels))]
    everything = np.arange(len(code))
    point = float(statistic(everything))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(labels), size=len(labels))
        draws[b] = statistic(np.concatenate([members[g] for g in pick]))
    draws = draws[np.isfinite(draws)]
    alpha = 1.0 - level
    low, high = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0]) if draws.size else (np.nan, np.nan)
    return {"value": point, "low": float(low), "high": float(high), "n_groups": int(len(labels))}


def design_effect(groups: np.ndarray, values: np.ndarray) -> dict:
    """How much evaluations inside one seed move together (intraclass correlation)."""
    groups, values = np.asarray(groups), np.asarray(values, dtype=float)
    labels, code = np.unique(groups, return_inverse=True)
    sizes = np.bincount(code)
    m = float(sizes.mean())
    if len(labels) < 2:
        return {"icc": None, "design_effect": None, "mean_group_size": m}      # one group says nothing about groups
    means = np.bincount(code, weights=values) / sizes
    grand = float(values.mean())
    between = float(np.sum(sizes * (means - grand) ** 2) / max(len(labels) - 1, 1))
    within = float(np.sum((values - means[code]) ** 2) / max(len(values) - len(labels), 1))
    icc = (between - within) / (between + (m - 1.0) * within) if (between + (m - 1.0) * within) > 0 else 0.0
    return {"icc": float(icc), "design_effect": float(1.0 + (m - 1.0) * icc), "mean_group_size": m}


# ------------------------------------------------------------------------------ a flag as a classifier
def confusion(flagged: Sequence[bool], failed: Sequence[bool], level: float = 0.95) -> dict:
    """Precision, recall and the confusion matrix of a flag against what actually failed."""
    flagged, failed = np.asarray(list(flagged), dtype=bool), np.asarray(list(failed), dtype=bool)
    tp = int(np.sum(flagged & failed))
    fp = int(np.sum(flagged & ~failed))
    fn = int(np.sum(~flagged & failed))
    tn = int(np.sum(~flagged & ~failed))
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "flagged_share": (tp + fp) / n if n else None,
        "failure_rate": (tp + fn) / n if n else None,
        "precision": precision, "precision_ci": clopper_pearson(tp, tp + fp, level) if tp + fp else None,
        "recall": recall, "recall_ci": clopper_pearson(tp, tp + fn, level) if tp + fn else None,
        "f1": f1,
        # The same facts read the other way: how often things go wrong with and without the flag.
        "failure_rate_flagged": precision,
        "failure_rate_unflagged": fn / (fn + tn) if fn + tn else None,
        "failure_rate_unflagged_ci": clopper_pearson(fn, fn + tn, level) if fn + tn else None,
    }


def pr_curve(score: Sequence[float], failed: Sequence[bool]) -> List[dict]:
    """Precision and recall at every threshold of a score where larger means riskier.

    One point per distinct score value: flag everything with a score at or above it.
    """
    score, failed = np.asarray(list(score), dtype=float), np.asarray(list(failed), dtype=bool)
    if score.size == 0:
        return []
    order = np.argsort(-score, kind="stable")
    s, y = score[order], failed[order]
    tp = np.cumsum(y)
    flagged = np.arange(1, len(y) + 1)
    last = np.r_[s[1:] != s[:-1], True]           # the last row of each run of tied scores
    total = max(int(y.sum()), 1)
    return [{"threshold": float(s[i]), "precision": float(tp[i] / flagged[i]), "recall": float(tp[i] / total),
             "flagged_share": float(flagged[i] / len(y))} for i in np.nonzero(last)[0]]


def average_precision(score: Sequence[float], failed: Sequence[bool]) -> Optional[float]:
    """Area under the precision-recall curve (step-wise, ties handled together)."""
    points = pr_curve(score, failed)
    if not points or not np.any(np.asarray(list(failed), dtype=bool)):
        return None
    area, previous = 0.0, 0.0
    for p in points:
        area += (p["recall"] - previous) * p["precision"]
        previous = p["recall"]
    return float(area)


def auc(score: Sequence[float], failed: Sequence[bool]) -> Optional[float]:
    """Probability that a failing evaluation has a higher score than a passing one."""
    score, failed = np.asarray(list(score), dtype=float), np.asarray(list(failed), dtype=bool)
    n_pos, n_neg = int(failed.sum()), int((~failed).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[failed].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def best_rule(candidates, failed: Sequence[bool]) -> dict:
    """The candidate flagging rule with the highest F1. Call this on calibration evaluations only.

    ``candidates`` yields ``(label, flagged)`` pairs, one boolean per evaluation. Ties go to the
    rule that flags fewer evaluations, then to the earlier candidate.
    """
    best = None
    for label, flagged in candidates:
        c = confusion(flagged, failed)
        key = (round(c["f1"], 12), -c["flagged_share"])
        if best is None or key > best[0]:
            best = (key, {"rule": label, **c})
    if best is None:
        raise ValueError("No candidate rules were given.")
    return best[1]


# ------------------------------------------------------------------------------ small summaries
def rmse(errors: Sequence[float]) -> float:
    errors = np.asarray(list(errors), dtype=float)
    return float(np.sqrt(np.mean(errors ** 2)))


def summarise_errors(groups: np.ndarray, errors: np.ndarray, truths: np.ndarray, *, threshold: float = 0.05,
                     rng: Optional[np.random.Generator] = None, n_boot: int = 2000) -> Dict[str, object]:
    """RMSE, bias, relative error and failure rate of one estimator, with seed-level intervals."""
    errors, truths = np.asarray(errors, dtype=float), np.asarray(truths, dtype=float)
    relative = np.abs(errors) / np.abs(truths)
    rng = rng or np.random.default_rng(0)
    return {
        "rmse": group_bootstrap(groups, lambda i: np.sqrt(np.mean(errors[i] ** 2)), rng=rng, n_boot=n_boot),
        "bias": group_bootstrap(groups, lambda i: np.mean(errors[i]), rng=rng, n_boot=n_boot),
        "mean_abs_error": group_bootstrap(groups, lambda i: np.mean(np.abs(errors[i])), rng=rng, n_boot=n_boot),
        "mean_relative_error": group_bootstrap(groups, lambda i: np.mean(relative[i]), rng=rng, n_boot=n_boot),
        "failure": rate(relative > threshold),
    }
