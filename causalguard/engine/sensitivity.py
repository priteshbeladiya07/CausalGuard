"""Unobserved confounding: the Γ sensitivity analysis (stretch goal).

The old policy acts on a hidden feature that also drives reward. The analyst
only sees the propensity given the *observed* features, so every weighting
estimator is biased and no interval warns about it.

Marginal-sensitivity-style bound. Suppose each recorded propensity may be wrong
by a factor of up to Γ in odds:

    1/Γ  <=  odds(true propensity) / odds(recorded propensity)  <=  Γ

Then each importance weight lies in a known interval, and the self-normalized
estimate is bounded by a linear-fractional program solved exactly by sorting
(Kallus and Zhou, 2018; Zhao, Small and Bhattacharya, 2019). We scan Γ, report
the smallest Γ at which the apparent improvement could disappear, and - because
the confounder is planted - check the bound against the truth.

That Γ is a conservative bound, not a detector. It says how much hidden
confounding the apparent lift would survive, in the worst case over every way the
propensities could be wrong, and before sampling noise. It does not say that
confounding is present: in the tool's default scenario, on 200 simulated datasets
with no hidden confounder, it came out at 1.5 or less in every one (median 1.15),
the same as with a strong confounder planted (median 1.10). A low value mostly
says that the lift is small; with a larger lift it comes out higher. See
NO_CONFOUNDER_CHECK.
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import numpy as np

from .bootstrap import count_chunks, percentile_interval
from .estimators import AUTO_CLIP
from .pipeline import evaluate_target, fit_reward_model
from .simulation import (ProgressFn, _noop, deploy, old_policy_from_config, stream, world_from_config)
from .policies import model_policy

STAGES = [
    ("world", "Simulate a world with a hidden feature"),
    ("nominal", "Estimate with the recorded propensities"),
    ("bounds", "Scan Γ and bound the estimate"),
    ("bootstrap", "Bootstrap the bounds"),
    ("check", "Check against the planted answer"),
]

GAMMA_CAP = 50.0

# What the bound does when nothing is hidden. Measured by ``scripts/run_validation.py report``
# (results/validation.json, "gamma") on 200 simulated datasets with no confounder, seeds
# 10000-10199, default settings. Shown beside every result so the number is read for what it is.
NO_CONFOUNDER_CHECK = {
    "datasets": 200,
    # These are for one scenario, the tool's defaults, where the apparent lift averages about 3 points.
    # A scenario with a larger lift triggers at a larger Γ: the number tracks the size of the lift.
    "scenario": "this tool's default scenario",
    "mean_abs_apparent_lift": 0.034,
    "median": 1.15, "p05": 1.03, "p95": 1.28,
    "share_at_or_below": {"1.1": 0.25, "1.25": 0.865, "1.5": 1.0, "2.0": 1.0},
    "median_with_strong_confounder": 1.10,
}


def msm_weight_bounds(target_prob_logged: np.ndarray, pscore: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds on each importance weight when propensity odds may be off by a factor Γ."""
    inverse_odds = 1.0 / pscore - 1.0
    low = target_prob_logged * (1.0 + inverse_odds / gamma)
    high = target_prob_logged * (1.0 + inverse_odds * gamma)
    return low, high


def extreme_weighted_means(y: np.ndarray, low: np.ndarray, high: np.ndarray,
                           counts: Optional[np.ndarray] = None):
    """Smallest and largest value of sum(w y) / sum(w) over low <= w <= high.

    ``y`` must be sorted ascending. The minimum puts the high weights on the
    smallest outcomes and the low weights on the rest, for some split point; the
    maximum mirrors it. Every split is evaluated with cumulative sums.

    ``low`` and ``high`` may be (n,) for one Γ or (G, n) for a grid of them; the
    result is a pair of floats or a pair of (G,) arrays to match.
    """
    single = low.ndim == 1
    low, high = np.atleast_2d(low), np.atleast_2d(high)
    if counts is not None:
        low, high = low * counts, high * counts
    zero = np.zeros((low.shape[0], 1))
    hy = np.hstack([zero, np.cumsum(high * y, axis=1)])
    ly = np.hstack([zero, np.cumsum(low * y, axis=1)])
    h = np.hstack([zero, np.cumsum(high, axis=1)])
    l = np.hstack([zero, np.cumsum(low, axis=1)])
    with np.errstate(divide="ignore", invalid="ignore"):
        lower = (hy + (ly[:, -1:] - ly)) / (h + (l[:, -1:] - l))
        upper = (ly + (hy[:, -1:] - hy)) / (l + (h[:, -1:] - h))
    lower, upper = np.nanmin(lower, axis=1), np.nanmax(upper, axis=1)
    if single:
        return float(lower[0]), float(upper[0])
    return lower, upper


class SensitivityProblem:
    """Pre-sorted data for repeated bound evaluations."""

    def __init__(self, reward: np.ndarray, target_prob_logged: np.ndarray, pscore: np.ndarray):
        order = np.argsort(reward, kind="stable")
        self.order = order
        self.y = reward[order].astype(float)
        self.tau = target_prob_logged[order]
        self.p = pscore[order]
        self.binary = bool(np.all((self.y == 0.0) | (self.y == 1.0)))
        self._grid = None
        self._design = None

    def bounds(self, gamma: float, counts: Optional[np.ndarray] = None) -> Tuple[float, float]:
        low, high = msm_weight_bounds(self.tau, self.p, gamma)
        return extreme_weighted_means(self.y, low, high, counts)

    def prepare_grid(self, gammas: np.ndarray) -> None:
        pairs = [msm_weight_bounds(self.tau, self.p, float(g)) for g in gammas]
        low, high = np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
        self._grid = (low, high)
        if self.binary:
            # With 0/1 rewards the best split is always between the zeros and the ones, so each
            # bound needs only four weighted sums per Γ. Stack them as columns of one matrix and
            # a whole batch of bootstrap resamples becomes a single matrix product.
            ones = self.y == 1.0
            self._design = np.hstack([(low * ones).T, (high * ~ones).T, (high * ones).T, (low * ~ones).T])

    def grid_bounds(self, counts: Optional[np.ndarray] = None):
        """Bounds for every Γ passed to ``prepare_grid``, optionally on one bootstrap resample."""
        low, high = self._grid
        return extreme_weighted_means(self.y, low, high, counts)

    def grid_bounds_many(self, counts: np.ndarray):
        """Bounds for every Γ on a batch of resamples. ``counts`` is (b, n) in sorted order."""
        if not self.binary:
            pairs = [self.grid_bounds(c) for c in counts]
            return np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
        ones_low, zeros_high, ones_high, zeros_low = np.split(counts @ self._design, 4, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return ones_low / (ones_low + zeros_high), ones_high / (ones_high + zeros_low)


def _bisect(fn: Callable[[float], bool], lo: float, hi: float, iterations: int = 40) -> Optional[float]:
    """Smallest value in [lo, hi] where ``fn`` turns true, assuming it is monotone."""
    if fn(lo):
        return lo
    if not fn(hi):
        return None
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if fn(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _crossing(gammas: np.ndarray, values: np.ndarray) -> Optional[float]:
    """First Γ where a curve that starts positive reaches zero (linear interpolation)."""
    if values[0] <= 0:
        return float(gammas[0])
    below = np.nonzero(values <= 0)[0]
    if below.size == 0:
        return None
    j = int(below[0])
    x0, x1, y0, y1 = gammas[j - 1], gammas[j], values[j - 1], values[j]
    return float(x0 + (x1 - x0) * y0 / (y0 - y1)) if y0 != y1 else float(x1)


def run_sensitivity(cfg: dict, progress: ProgressFn = _noop,
                    should_stop: Callable[[], bool] = lambda: False) -> dict:
    started = time.perf_counter()
    seed, n = int(cfg["seed"]), int(cfg["n_rounds"])
    ci_level, n_boot = float(cfg["ci_level"]), int(cfg["n_bootstrap"])
    kappa, rho = float(cfg["hidden_reward"]), float(cfg["hidden_policy"])

    progress("world", 0.03, "Logging rounds under a policy that sees the hidden feature")
    world = world_from_config(cfg, seed, confounding=kappa)
    old = old_policy_from_config(world, cfg, seed, hidden_strength=rho)
    new = model_policy(world, noise=float(cfg["new_noise"]), beta=float(cfg["new_beta"]),
                       epsilon=float(cfg["epsilon"]), rng=stream(seed, 12), label="New policy")
    logs = deploy(world, old, period=0, n=n, drift=0.0, rng=stream(seed, 31, 0))
    data = logs.logged()                      # pscore = P(a | x): the hidden feature is averaged out
    rows = np.arange(n)
    target_probs = new.probs(logs.x)
    tau_logged = target_probs[rows, logs.action]
    true_pscore = logs.probs[rows, logs.action]

    truth_target = logs.value_of(target_probs)
    truth_logging = logs.value_of(logs.probs)
    true_lift = truth_target - truth_logging

    progress("nominal", 0.15, "Running the estimators on the recorded propensities")
    q_hat = fit_reward_model(data, n_folds=3, rng=stream(seed, 21, 0))
    nominal = evaluate_target(data, target_probs, q_hat, clip=AUTO_CLIP, n_bootstrap=n_boot, ci_level=ci_level,
                              rng=stream(seed, 22, 0), logging_probs=logs.observable_probs)
    for key in ("_replicates", "_terms", "_meta"):
        nominal.pop(key)
    for row in nominal["estimates"]:
        row["error"] = row["value"] - truth_target
        row["relative_error"] = abs(row["error"]) / abs(truth_target) if truth_target else None
        row["covers"] = bool(row["low"] <= truth_target <= row["high"]) if row["low"] is not None else None
        row["lift_error"] = row["lift"] - true_lift
    snipw = next(e for e in nominal["estimates"] if e["key"] == "snipw")
    baseline = logs.mean_reward

    # What an analyst who could see the hidden feature would get.
    w_true = tau_logged / true_pscore
    oracle_value = float(np.sum(w_true * logs.reward) / np.sum(w_true))

    # The planted answer: how far the true propensities really are from the recorded ones.
    odds_ratio = (true_pscore / (1.0 - np.clip(true_pscore, None, 1 - 1e-12))) / (
        data.pscore / (1.0 - np.clip(data.pscore, None, 1 - 1e-12)))
    row_gamma = np.maximum(odds_ratio, 1.0 / odds_ratio)
    planted = {name: float(np.quantile(row_gamma, q)) for name, q in
               (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))}
    check_points = [("Γ covering 95% of rounds", planted["p95"]),
                    ("Γ covering 99% of rounds", planted["p99"]),
                    ("Γ covering every round", planted["max"])]

    progress("bounds", 0.35, "Scanning Γ")
    problem = SensitivityProblem(logs.reward, tau_logged, data.pscore)
    gamma_max = float(cfg["gamma_max"])
    gammas = np.round(np.linspace(1.0, gamma_max, 41), 6)
    n_grid = len(gammas)
    # The three planted levels ride along so they share the bootstrap resamples.
    all_gammas = np.concatenate([gammas, [min(g, 1e6) for _, g in check_points]])
    problem.prepare_grid(all_gammas)
    all_lower, all_upper = problem.grid_bounds()
    lower, upper = all_lower[:n_grid], all_upper[:n_grid]

    progress("bootstrap", 0.5, "Bootstrapping the bounds")
    boot_lower = np.empty((n_boot, len(all_gammas)))
    boot_upper = np.empty((n_boot, len(all_gammas)))
    boot_base = np.empty(n_boot)
    reward_sorted = problem.y
    done = 0
    for counts in count_chunks(n, n_boot, stream(seed, 24, 0)):
        if should_stop():
            break
        counts = counts[:, problem.order]
        b = counts.shape[0]
        boot_base[done:done + b] = counts @ reward_sorted / n
        boot_lower[done:done + b], boot_upper[done:done + b] = problem.grid_bounds_many(counts)
        done += b
        progress("bootstrap", 0.5 + 0.4 * done / n_boot, f"Resample {done} of {n_boot}")
    boot_lower, boot_upper, boot_base = boot_lower[:done], boot_upper[:done], boot_base[:done]
    alpha = 1.0 - ci_level
    all_lower_ci = np.quantile(boot_lower, alpha / 2.0, axis=0)
    all_upper_ci = np.quantile(boot_upper, 1.0 - alpha / 2.0, axis=0)
    lower_ci, upper_ci = all_lower_ci[:n_grid], all_upper_ci[:n_grid]
    lift_lower_ci = np.quantile(boot_lower[:, :n_grid] - boot_base[:, None], alpha / 2.0, axis=0)
    lift_upper_ci = np.quantile(boot_upper[:, :n_grid] - boot_base[:, None], 1.0 - alpha / 2.0, axis=0)
    base_ci = percentile_interval(boot_base, ci_level) or {"low": None, "high": None}

    curve = [{
        "gamma": float(g),
        "lower": float(lower[j]), "upper": float(upper[j]),
        "lower_ci": float(lower_ci[j]), "upper_ci": float(upper_ci[j]),
        "lift_lower": float(lower[j] - baseline), "lift_upper": float(upper[j] - baseline),
        "lift_lower_ci": float(lift_lower_ci[j]), "lift_upper_ci": float(lift_upper_ci[j]),
    } for j, g in enumerate(gammas)]

    progress("check", 0.93, "Checking against the planted answer")
    apparent_lift = snipw["value"] - baseline
    if apparent_lift > 0:
        direction = "improvement"
        critical = _bisect(lambda g: problem.bounds(g)[0] <= baseline, 1.0, GAMMA_CAP)
        conservative = _crossing(gammas, lift_lower_ci)
    elif apparent_lift < 0:
        direction = "decline"
        critical = _bisect(lambda g: problem.bounds(g)[1] >= baseline, 1.0, GAMMA_CAP)
        conservative = _crossing(gammas, -lift_upper_ci)
    else:
        direction, critical, conservative = "none", 1.0, 1.0

    # The Γ at which the bound first reaches the truth, allowing for sampling noise at Γ = 1.
    needed = _bisect(lambda g: (lambda lo, hi: lo <= truth_target <= hi)(*problem.bounds(g)), 1.0, GAMMA_CAP)

    checks = []
    for i, (label, g) in enumerate(check_points):
        j = n_grid + i
        checks.append({
            "label": label, "gamma": float(g),
            "lower": float(all_lower[j]), "upper": float(all_upper[j]),
            "lower_ci": float(all_lower_ci[j]), "upper_ci": float(all_upper_ci[j]),
            "contains_truth": bool(all_lower_ci[j] <= truth_target <= all_upper_ci[j]),
        })

    lift_is_real = (true_lift > 0) if direction == "improvement" else (true_lift < 0) if direction == "decline" else None
    survives_planted = None if critical is None else bool(critical > planted["max"])
    verdict = _verdict(direction, apparent_lift, true_lift, critical, conservative, planted, lift_is_real)

    progress("check", 1.0, "Done")
    return {
        "kind": "sensitivity",
        "config": cfg,
        "stages": [{"key": k, "label": v} for k, v in STAGES],
        "n": n,
        "truth": {"target": truth_target, "logging": truth_logging, "lift": true_lift},
        "observed": {"logged_average": baseline, "low": base_ci["low"], "high": base_ci["high"]},
        "nominal": nominal["estimates"],
        "diagnostics": nominal["diagnostics"],
        "oracle": {"value": oracle_value, "error": oracle_value - truth_target,
                   "lift": oracle_value - baseline},
        "curve": curve,
        "critical_gamma": {
            "direction": direction, "point": critical, "conservative": conservative,
            "cap": GAMMA_CAP, "scan_max": gamma_max, "apparent_lift": apparent_lift,
            # How to read "point": in the worst case the lift survives hidden confounding below it, before
            # sampling noise ("conservative" allows for that). It is a worst-case bound and in the default
            # scenario it triggers this low with or without a confounder.
            "reading": "conservative_bound", "no_confounder_check": NO_CONFOUNDER_CHECK,
        },
        "planted": {"quantiles": planted, "needed_gamma": needed, "checks": checks,
                    "hidden_reward": kappa, "hidden_policy": rho},
        "verdict": verdict,
        "summary": {
            "apparent_lift": apparent_lift, "true_lift": true_lift, "critical_gamma": critical,
            "planted_gamma": planted["max"], "needed_gamma": needed, "headline": verdict["headline"],
            "survives_planted": survives_planted, "flag": nominal["diagnostics"]["flag"]["level"],
        },
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


def _verdict(direction, apparent_lift, true_lift, critical, conservative, planted, lift_is_real) -> dict:
    if direction == "none":
        headline = "There is no apparent change to stress-test."
    elif critical is None:
        headline = (f"Conservative bound: in the worst case the apparent {direction} survives hidden confounding at "
                    f"every Γ up to {GAMMA_CAP:g}.")
    elif conservative is not None and conservative <= 1.0:
        # The lift's own interval already includes zero: the point value of the bound would be a number
        # like 1.01 that says nothing, and quoting it as a result would claim more than the data hold.
        headline = (f"Conservative bound: the apparent {direction} is inside sampling noise even at Γ = 1, "
                    "with nothing hidden.")
    else:
        noise = "" if conservative is None else f" ({conservative:.2f} once sampling noise is allowed for)"
        headline = (f"Conservative bound: in the worst case the apparent {direction} survives hidden confounding "
                    f"only up to Γ = {critical:.2f}{noise}.")
    # "Fragile" here means not certified at the planted level. It is not a detection of confounding.
    fragile = critical is not None and critical <= planted["max"]
    if direction == "none":
        outcome = "nothing_to_test"
    elif lift_is_real and not fragile:
        outcome = "real_and_certified"
    elif lift_is_real and fragile:
        outcome = "real_but_uncertifiable"
    elif not lift_is_real and fragile:
        outcome = "artefact_and_warned"
    else:
        outcome = "artefact_and_missed"
    return {
        "headline": headline,
        "direction": direction,
        "outcome": outcome,
        "lift_is_real": lift_is_real,
        "fragile_at_planted_level": fragile,
        "certified_at_planted_level": bool(direction != "none" and not fragile),
        "apparent_lift": apparent_lift,
        "true_lift": true_lift,
    }
