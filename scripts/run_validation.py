"""The validation runs behind RESULTS.md.

    python scripts/run_validation.py calibrate      # choose thresholds, on calibration seeds only
    python scripts/run_validation.py report         # every reported number, on separate seeds
    python scripts/run_validation.py figures        # redraw the figures from the saved results

The seed sets, and what each has been used for:

    2026-2045     the 20 seeds the earlier numbers came from (re-run here as "old")
    20000-20199   calibration: the weight cap, the number of resamples and the flag's thresholds
                  are chosen here
    10000-10199   reporting: every number that is quoted, except the flag's. No threshold was chosen
                  here, but the flag's first version was scored on these seeds and then redesigned,
                  so for the flag they are seen data
    30000-30099   seen data for the flag as well: its second calibrated version was scored here,
                  and the review of that scoring led to the present one. Not run any more; the
                  numbers are kept in results/flag_history.json
    50000-50099   the flag's reporting set: scored once, with the flag as shipped
    90000-        what a ``--seeds N`` trial run uses in place of 50000-50099, so that trying the
                  code out can never be the first look at them (one six-seed trial of the final code
                  ran on 40000-40005 before this was arranged; those seeds are used for nothing)

``calibrate`` writes results/calibration.json and prints the rules it chose. They are then written
into ``causalguard/engine/diagnostics.py`` by hand, with this file named as their source
(tests/test_results_consistency.py fails if the two ever disagree), and ``report`` scores them.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")            # one thread per worker process; the workers run side by side

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from causalguard.engine import params  # noqa: E402
from causalguard.engine import validation as V  # noqa: E402
from causalguard.engine.bootstrap import BLOCK_SCHEMES, bootstrap_means  # noqa: E402
from causalguard.engine.pipeline import pooled_estimate  # noqa: E402
from causalguard.engine.sensitivity import run_sensitivity  # noqa: E402
from causalguard.engine.simulation import simulate, stream  # noqa: E402

OLD_SEEDS = (2026, 20)
CALIBRATION_SEEDS = (20_000, 200)
REPORTING_SEEDS = (10_000, 200)
# The flag's thresholds are chosen over several log sizes and reward rates at once, so that a level
# means the same thing for a small log and a large one, and for a common reward and a rare one.
# (Chosen at 5,000 rounds only and written as a share of the log, they did not carry over: scored
# at 1,000 and 20,000 rounds on seeds 10000-10099, the same thresholds were right 88% of the time
# and 11% of the time. And an effective sample size that is ample when 70% of rounds are rewarded
# is far too small when 0.4% are, as on the Open Bandit logs.) The flag is scored on seeds nothing
# was chosen on, including two conditions it never saw in calibration. See the header for which seeds.
FLAG_CONDITIONS = {
    "1,000 rounds": {"n_rounds": 1000},
    "2,500 rounds": {"n_rounds": 2500},
    "5,000 rounds": {"n_rounds": 5000},
    "10,000 rounds": {"n_rounds": 10000},
    "20,000 rounds": {"n_rounds": 20000},
    "5,000 rounds, rarer reward": {"n_rounds": 5000, "base_logit": -1.0},
    "5,000 rounds, rare reward": {"n_rounds": 5000, "base_logit": -2.5},
    "20,000 rounds, rare reward": {"n_rounds": 20000, "base_logit": -2.5},
}
UNSEEN_CONDITIONS = {            # scored only, never calibrated on
    "2,500 rounds, rarer reward": {"n_rounds": 2500, "base_logit": -1.0},
    "10,000 rounds, rare reward": {"n_rounds": 10000, "base_logit": -2.5},
}
FLAG_CALIBRATION_SEEDS = (20_000, 100)
SEEN_FLAG_SEEDS = (30_000, 100)       # an earlier version of the flag was scored here; never run again
TRANSFER_SEEDS = (50_000, 100)        # the flag as shipped is scored here, once
TRIAL_FLAG_SEEDS = (90_000, 100)      # a --seeds trial run scores the flag here instead
PARSIMONY = 0.01          # a second threshold must add more than this much F1 to be kept

ESTIMATORS = ["naive", "dm", "ipw", "snipw", "dr", "dros"]
WEIGHTING = ["ipw", "snipw", "dr"]            # "any weighting-based estimate": the flag's original target
ROBUST = ["snipw", "dr"]                      # the two the abstract's claim rests on
FAILURE = 0.05                                # an estimate fails when it misses the truth by more than 5%
LEVEL = 0.95

# The settings the earlier numbers were produced with, re-run for a like-for-like "old" column.
OLD_SETTINGS = {"clip": 20.0, "n_bootstrap": 300}
OLD_FLAG = {"ess_caution": 0.20, "ess_unreliable": 0.05, "ess_absolute": 100.0, "clip_caution": 0.001,
            "clip_unreliable": 0.01, "tail_caution": 0.30, "tail_unreliable": 0.60}

# The flag's first calibrated version: effective sample size as a share of the log, chosen at 5,000 rounds
# only. It was scored on the reporting seeds before it was replaced (see RESULTS.md, section 3), so it is
# kept here, whole, to be shown beside what replaced it. ``first_flag_level`` reproduces that run's counts
# on seeds 10000-10199 exactly (409 / 494 / 97 by level).
FIRST_FLAG = {"ess_caution": 0.135, "ess_unreliable": 0.04, "ess_absolute": 100.0, "clip_unreliable": 0.001}

# The version before the present one: SNIPW's and DR's predicted standard error for both levels.
# It was scored on seeds 30000-30099; kept to be shown beside the others on seeds none of them has seen.
PREVIOUS_FLAG = {"caution": 0.025, "unreliable": 0.0425}

CLIP_CANDIDATES = {"20": 20.0, "50": 50.0, "sqrt(n)": 0.0, "100": 100.0, "none": None}
# Candidate flagging rules. A primary score says how much usable data the weights leave; an optional
# secondary score says how much of it was capped. "below"/"above" is the side that raises the flag.
PRIMARY = {
    "effective rounds": ("ess", "below", [float(v) for v in range(25, 3001, 25)]),
    "effective rounds as a share of the log": ("ess_share", "below", [round(float(v), 3) for v in np.arange(0.01, 0.5001, 0.005)]),
    "predicted relative standard error": ("rse", "above", [round(float(v), 4) for v in np.arange(0.005, 0.2001, 0.0025)]),
    "predicted relative standard error of IPW": ("rse_ipw", "above",
                                                 [round(float(v), 4) for v in np.arange(0.005, 0.2001, 0.0025)]),
}
SECONDARY = {
    "clipped share": ("clipped_share", "above", [round(float(v), 4) for v in np.arange(0.0, 0.00501, 0.0002)]),
    "clipped rounds": ("clipped_count", "above", [float(v) for v in range(0, 41)]),
}

GAMMA_LEVELS = {
    "none": {"hidden_reward": 0.0, "hidden_policy": 0.0},
    "weak": {"hidden_reward": 0.5, "hidden_policy": 0.25},
    "moderate": {"hidden_reward": 1.0, "hidden_policy": 0.5},
    "strong": {"hidden_reward": 2.0, "hidden_policy": 1.0},
}
GAMMA_THRESHOLDS = [1.1, 1.25, 1.5, 2.0, 3.0]

# One logged period, no drift, a new policy that really is better: the errors here are the estimators' own.
STRESS_BASE = {"mode": "before_after", "drift": 0.0, "new_kind": "model", "new_beta": 3.0, "new_noise": 0.2}
STRESS_SCENARIOS = {
    "baseline": {},
    "propensity noise 10%": {"pscore_noise": 0.10},
    "propensity noise 25%": {"pscore_noise": 0.25},
    "propensity noise 50%": {"pscore_noise": 0.50},
    "systematic propensity error": {"pscore_power": 0.75},
    "weak overlap": {"old_beta": 5.0, "epsilon": 0.005, "new_beta": 5.0, "new_noise": 1.5},
    "wrong reward model": {"reward_model": "constant"},
    "both wrong: noise 10%": {"reward_model": "constant", "pscore_noise": 0.10},
    "both wrong: noise 25%": {"reward_model": "constant", "pscore_noise": 0.25},
    "both wrong: noise 50%": {"reward_model": "constant", "pscore_noise": 0.50},
    "both wrong: systematic": {"reward_model": "constant", "pscore_power": 0.75},
    # The constant above is the logged average: wrong in shape, right in level, which is the mildest way for a
    # reward model to be wrong and the one that protects DR best. These are harsher.
    "wrong reward model, level too": {"reward_model": "constant", "reward_model_level": 0.5},
    "wrong reward model, actions mixed up": {"reward_model_shift": 1},
    "both wrong, level too: noise 25%": {"reward_model": "constant", "reward_model_level": 0.5, "pscore_noise": 0.25},
    "both wrong, level too: noise 50%": {"reward_model": "constant", "reward_model_level": 0.5, "pscore_noise": 0.50},
    "both wrong, level too: systematic": {"reward_model": "constant", "reward_model_level": 0.5, "pscore_power": 0.75},
    "both wrong, actions mixed up: noise 50%": {"reward_model_shift": 1, "pscore_noise": 0.50},
}
# Engine options that are not lab settings.
STUDY_ONLY_KEYS = ("pscore_power", "base_logit", "reward_model_level", "reward_model_shift")


# ------------------------------------------------------------------------------ configurations
def lab_cfg(**overrides) -> dict:
    extra = {k: overrides.pop(k) for k in STUDY_ONLY_KEYS if k in overrides}
    clean, errors = params.validate("simulation", {**params.defaults("simulation"), **overrides})
    assert not errors, errors
    return {**clean, **extra}


def loop_cfg(**overrides) -> dict:
    extra = {k: overrides.pop(k) for k in STUDY_ONLY_KEYS if k in overrides}
    clean, errors = params.validate("benchmark", {**params.defaults("benchmark"), **overrides})
    assert not errors, errors
    clean["mode"] = "closed_loop" if clean["n_deployments"] > 1 else "before_after"
    clean.setdefault("refit_memory", "all")
    return {**clean, **extra}


def gamma_cfg(**overrides) -> dict:
    clean, errors = params.validate("sensitivity", {**params.defaults("sensitivity"), **overrides})
    assert not errors, errors
    return clean


# ------------------------------------------------------------------------------ workers (one seed each)
def cell(seed: int, r: dict) -> dict:
    """What is kept from one evaluated round."""
    d = r["diagnostics"]
    out = {
        "seed": seed, "round": r["round"], "n": r["n"], "truth": r["truth"]["target"], "true_lift": r["truth"]["lift"],
        "ess": d["ess"], "ess_ratio": d["ess_ratio"], "clipped_share": d["clipped_share"], "clip": d["clip"],
        "rse": d["predicted_relative_se"], "rse_ipw": d["predicted_relative_se_ipw"],
        "logged_mean": r["observed"]["before"],
        "tail": d["top_1pct_weight_share"], "mean_weight": d["mean_weight"], "mean_weight_se": d["mean_weight_se"],
        "max_weight": d["max_weight"], "unsupported": d["unsupported_mass"], "flag": d["flag"]["level"],
        "est": {e["key"]: [e["value"], e["low"], e["high"]] for e in r["estimates"]},
        "se": {e["key"]: e["se"] for e in r["estimates"]}, "lam": r.get("shrinkage_lambda"),
        "lift": {e["key"]: [e["lift"], e["lift_low"], e["lift_high"]] for e in r["estimates"]},
    }
    if "ranking" in r:
        out["spearman"], out["picks"] = r["ranking"]["spearman"], r["ranking"]["picks_winner"]
    return out


def pooled_block(seed: int, captured: list, tag: int) -> dict:
    """One estimate pooled over a seed's refit rounds, with an interval from each resampling scheme."""
    truth = float(np.average([c["result"]["truth"]["target"] for c in captured],
                             weights=[c["result"]["n"] for c in captured]))
    out = {"truth": truth, "schemes": {}}
    for k, scheme in enumerate(BLOCK_SCHEMES):
        pooled = pooled_estimate([c["terms"] for c in captured], n_bootstrap=1000, ci_level=LEVEL,
                                 rng=stream(seed, tag, k), scheme=scheme)
        out["schemes"][scheme] = {e["key"]: [e["value"], e["low"], e["high"]] for e in pooled["estimates"]}
    return out


def old_settings_run(seed: int, overrides: dict, with_pooled: bool) -> dict:
    """The same seed with the earlier settings (weights capped at 20, 300 resamples per round)."""
    captured = []
    rounds = simulate(loop_cfg(**{**overrides, **OLD_SETTINGS}), seed=seed, rank=True, inspect=captured.append)
    out = {"old": [cell(seed, r) for r in rounds]}
    if with_pooled:
        out["pooled_old"] = pooled_block(seed, captured, 29)
    return out


def pooled_old_worker(seed: int) -> dict:
    return {"seed": seed, "pooled": old_settings_run(seed, {}, True)["pooled_old"]}


def loop_worker(job) -> dict:
    seed, overrides, with_old, with_pooled, clip_study = job
    captured = []
    rounds = simulate(loop_cfg(**dict(overrides)), seed=seed, rank=True, inspect=captured.append)
    out = {"seed": seed, "new": [cell(seed, r) for r in rounds]}
    if with_old:
        out.update(old_settings_run(seed, dict(overrides), with_pooled))
    if with_pooled:
        out["pooled"] = pooled_block(seed, captured, 27)
    if clip_study:
        # The doubly robust estimate under each candidate clipping rule, on the very same logs.
        out["clip_study"] = []
        for c in captured:
            w, resid, dm = c["meta"]["weights"], c["meta"]["residual"], c["terms"]["dm"]
            n, truth = len(w), c["result"]["truth"]["target"]
            row = {"round": c["result"]["round"], "truth": truth, "rules": {}}
            columns, names = [], []
            for name, setting in CLIP_CANDIDATES.items():
                cap = np.inf if setting is None else (np.sqrt(n) if setting == 0 else setting)
                columns.append(dm + np.minimum(w, cap) * resid)
                names.append(name)
            replicates = bootstrap_means(np.column_stack(columns), 1000, stream(seed, 28, c["round_index"]))
            for j, name in enumerate(names):
                low, high = np.quantile(replicates[:, j], [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
                row["rules"][name] = [float(columns[j].mean()), float(low), float(high)]
            out["clip_study"].append(row)
    return out


def lab_worker(job) -> dict:
    seed, overrides, with_old = job
    out = {"seed": seed, "new": cell(seed, simulate(lab_cfg(**overrides), seed=seed)[0])}
    if with_old:
        out["old"] = cell(seed, simulate(lab_cfg(**{**overrides, "clip": OLD_SETTINGS["clip"]}), seed=seed)[0])
    return out


def gamma_worker(job) -> dict:
    seed, overrides = job
    r = run_sensitivity(gamma_cfg(seed=seed, n_bootstrap=300, **overrides))
    snipw = next(e for e in r["nominal"] if e["key"] == "snipw")
    dr = next(e for e in r["nominal"] if e["key"] == "dr")
    g, planted = r["critical_gamma"], r["planted"]
    return {
        "seed": seed, "direction": g["direction"], "apparent_lift": g["apparent_lift"], "true_lift": r["truth"]["lift"],
        "lift_is_real": r["verdict"]["lift_is_real"], "critical": g["point"], "critical_with_noise": g["conservative"],
        "scan_max": g["scan_max"], "needed": planted["needed_gamma"], "planted": planted["quantiles"],
        "lift_significant": bool(snipw["lift_low"] > 0 or snipw["lift_high"] < 0),
        "snipw_covers": snipw["covers"], "dr_covers": dr["covers"], "dr_error": dr["error"],
        "checks_contain_truth": [c["contains_truth"] for c in planted["checks"]],
        "outcome": r["verdict"]["outcome"], "flag": r["diagnostics"]["flag"]["level"],
    }


def stress_worker(job) -> dict:
    seed, overrides = job
    return cell(seed, simulate(lab_cfg(**{**STRESS_BASE, **overrides}), seed=seed)[0])


def run_pool(worker, jobs, workers: int, label: str) -> list:
    started = time.perf_counter()
    if workers <= 1:
        out = [worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(worker, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
    print(f"  {label}: {len(jobs)} runs in {time.perf_counter() - started:.0f} s", file=sys.stderr)
    return out


def seeds(spec, limit=None) -> list:
    first, count = spec
    return list(range(first, first + (min(count, limit) if limit else count)))


# ------------------------------------------------------------------------------ summaries
def arrays(cells: list, key: str):
    est = np.array([[np.nan if v is None else v for v in c["est"][key]] for c in cells], dtype=float)
    truth = np.array([c["truth"] for c in cells])
    return est, truth


def estimator_summary(cells: list, key: str, rng: np.random.Generator) -> dict:
    groups = np.array([c["seed"] for c in cells])
    rounds = np.array([c["round"] for c in cells])
    est, truth = arrays(cells, key)
    error = est[:, 0] - truth
    relative = np.abs(error) / np.abs(truth)
    covers = (est[:, 1] <= truth) & (truth <= est[:, 2])
    width = est[:, 2] - est[:, 1]
    out = V.summarise_errors(groups, error, truth, threshold=FAILURE, rng=rng)
    # Neither happens in the runs behind RESULTS.md. Counted so that the file says so: an estimate that is
    # not a number would drop out of "failed", and a missing interval out of the mean width.
    out["estimates_not_a_number"] = int(np.sum(~np.isfinite(est[:, 0])))
    out["intervals_missing"] = int(np.sum(~np.isfinite(est[:, 1]) | ~np.isfinite(est[:, 2])))
    out["coverage"] = V.rate(covers, LEVEL)
    out["coverage_by_seed"] = V.group_bootstrap(groups, lambda i: covers[i].mean(), rng=rng)
    out["coverage_design_effect"] = V.design_effect(groups, covers.astype(float))
    out["mean_width"] = float(np.nanmean(width))
    out["by_round"] = []
    for r in sorted(set(rounds.tolist())):
        m = rounds == r
        out["by_round"].append({
            "round": int(r), "rmse": V.group_bootstrap(groups[m], lambda i, m=m: V.rmse(error[m][i]), rng=rng, n_boot=1000),
            "mean_relative_error": float(relative[m].mean()), "coverage": V.rate(covers[m], LEVEL),
            "mean_width": float(np.nanmean(width[m])), "failure": V.rate(relative[m] > FAILURE, LEVEL),
        })
    last, first = rounds.max(), rounds.min()
    if last > first:
        def growth(i):
            a, b = error[i][rounds[i] == first], error[i][rounds[i] == last]
            return V.rmse(b) / V.rmse(a) if len(a) and len(b) and V.rmse(a) > 0 else np.nan
        out["rmse_growth_last_over_first"] = V.group_bootstrap(groups, growth, rng=rng, n_boot=1000)
        # Per seed: the slope of relative error against the round number, averaged over seeds.
        slopes, slope_seed = [], []
        for s in np.unique(groups):
            m = groups == s
            if m.sum() > 1:
                slopes.append(np.polyfit(rounds[m], relative[m], 1)[0])
                slope_seed.append(s)
        slopes = np.array(slopes)
        out["relative_error_slope_per_round"] = V.group_bootstrap(np.array(slope_seed), lambda i: slopes[i].mean(),
                                                                  rng=rng, n_boot=1000)
    if key != "naive" and "spearman" in cells[0]:
        rho = np.array([np.nan if c["spearman"].get(key) is None else c["spearman"][key] for c in cells])
        picks = np.array([bool(c["picks"][key]) for c in cells])
        out["spearman"] = V.group_bootstrap(groups, lambda i: np.nanmean(rho[i]), rng=rng)
        out["spearman_min"] = float(np.nanmin(rho))
        out["spearman_perfect_share"] = float(np.nanmean(rho >= 1.0 - 1e-12))
        out["picks_best_policy"] = V.rate(picks, LEVEL)
    return out


def failures(cells: list) -> dict:
    out = {}
    for key in ("ipw", "snipw", "dr", "dros", "dm"):
        est, truth = arrays(cells, key)
        with np.errstate(invalid="ignore"):
            out[key] = ~np.isfinite(est[:, 0]) | (np.abs(est[:, 0] - truth) / np.abs(truth) > FAILURE)
    out["any"] = out["ipw"] | out["snipw"] | out["dr"]
    out["robust"] = out["snipw"] | out["dr"]
    return out


def old_flag_level(c: dict) -> str:
    """The flag as it was before calibration (thresholds from the earlier diagnostics.py)."""
    level = 0
    t = OLD_FLAG
    if c["ess_ratio"] < t["ess_unreliable"] or c["ess"] < t["ess_absolute"]:
        level = 2
    elif c["ess_ratio"] < t["ess_caution"]:
        level = max(level, 1)
    if c["clipped_share"] > t["clip_unreliable"]:
        level = 2
    elif c["clipped_share"] > t["clip_caution"]:
        level = max(level, 1)
    if c["tail"] > t["tail_unreliable"]:
        level = 2
    elif c["tail"] > t["tail_caution"]:
        level = max(level, 1)
    gap, noise = abs(c["mean_weight"] - 1.0), 3.0 * c["mean_weight_se"]
    if gap > max(0.30, noise):
        level = 2
    elif gap > max(0.10, noise):
        level = max(level, 1)
    if c.get("unsupported") is not None:
        if c["unsupported"] > 0.05:
            level = 2
        elif c["unsupported"] > 0.01:
            level = max(level, 1)
    return ("reliable", "caution", "unreliable")[level]


def first_flag_level(c: dict) -> str:
    """The flag's first calibrated version, with the floors it had."""
    t = FIRST_FLAG
    level = 0
    if c["ess_ratio"] < t["ess_unreliable"] or c["ess"] < t["ess_absolute"] or c["clipped_share"] > t["clip_unreliable"]:
        level = 2
    elif c["ess_ratio"] < t["ess_caution"]:
        level = 1
    gap, noise = abs(c["mean_weight"] - 1.0), 3.0 * c["mean_weight_se"]
    if gap > max(0.30, noise):
        level = 2
    elif gap > max(0.10, noise):
        level = max(level, 1)
    if c.get("unsupported") is not None:
        if c["unsupported"] > 0.05:
            level = 2
        elif c["unsupported"] > 0.01:
            level = max(level, 1)
    return ("reliable", "caution", "unreliable")[level]


def previous_flag_level(c: dict) -> str:
    """The flag's previous version (one score for both levels), with the floors it had."""
    level = 0
    if c["rse"] is None:
        level = 2 if c["ess"] < 375.0 else 1 if c["ess"] < 700.0 else 0
    elif c["rse"] > PREVIOUS_FLAG["unreliable"]:
        level = 2
    elif c["rse"] > PREVIOUS_FLAG["caution"]:
        level = 1
    gap, noise = abs(c["mean_weight"] - 1.0), 3.0 * c["mean_weight_se"]
    if gap > max(0.30, noise):
        level = 2
    elif gap > max(0.10, noise):
        level = max(level, 1)
    if c.get("unsupported") is not None:
        if c["unsupported"] > 0.05:
            level = 2
        elif c["unsupported"] > 0.01:
            level = max(level, 1)
    return ("reliable", "caution", "unreliable")[level]


def score_only_level(c: dict) -> str:
    """The level the calibrated score gives by itself, before the floors that were not calibrated
    (mean weight, unsupported choices, fewer than 100 effective rounds, no reward in the log)."""
    from causalguard.engine import diagnostics as D
    if c["rse"] is not None:
        return ("unreliable" if c["rse"] > D.RELATIVE_SE_UNRELIABLE else
                "caution" if c["rse_ipw"] is not None and c["rse_ipw"] > D.RELATIVE_SE_IPW_CAUTION else "reliable")
    return "unreliable" if c["ess"] < D.ESS_UNRELIABLE else "caution" if c["ess"] < D.ESS_CAUTION else "reliable"


def flag_inputs(cells: list) -> dict:
    n = np.array([c["n"] for c in cells], dtype=float)
    ess = np.array([c["ess"] for c in cells])
    clipped = np.array([c["clipped_share"] for c in cells])
    rse = np.array([np.inf if c["rse"] is None else c["rse"] for c in cells])
    rse_ipw = np.array([np.inf if c.get("rse_ipw") is None else c["rse_ipw"] for c in cells])
    return {"ess": ess, "ess_share": ess / n, "rse": rse, "rse_ipw": rse_ipw, "clipped_share": clipped,
            "clipped_count": clipped * n}


def fires(inputs: dict, score: str, side: str, threshold: float) -> np.ndarray:
    return inputs[score] < threshold if side == "below" else inputs[score] > threshold


def apply_rule(rule: dict, inputs: dict) -> np.ndarray:
    """Flag when the primary score is past its threshold, or the secondary one is past its own."""
    flagged = np.zeros(len(inputs["ess"]), dtype=bool)
    for part in ("primary", "secondary"):
        if rule.get(part):
            flagged |= fires(inputs, rule[part]["score"], rule[part]["side"], rule[part]["threshold"])
    return flagged


def rule_candidates(inputs: dict, primary, secondary):
    """Every rule of one family; ``None`` leaves that part out."""
    first = [None] if primary is None else [{"name": primary, "score": PRIMARY[primary][0], "side": PRIMARY[primary][1],
                                             "threshold": t} for t in PRIMARY[primary][2]]
    second = [None] if secondary is None else [{"name": secondary, "score": SECONDARY[secondary][0],
                                                "side": SECONDARY[secondary][1], "threshold": t}
                                               for t in SECONDARY[secondary][2]]
    for a in first:
        hit_a = np.zeros(len(inputs["ess"]), dtype=bool) if a is None else fires(inputs, a["score"], a["side"], a["threshold"])
        for b in second:
            hit_b = np.zeros(len(inputs["ess"]), dtype=bool) if b is None else fires(inputs, b["score"], b["side"], b["threshold"])
            yield {"primary": a, "secondary": b}, hit_a | hit_b


def choose_rule(cells: list, failed: np.ndarray) -> dict:
    """The best rule by F1, preferring one threshold unless a second adds more than PARSIMONY."""
    inputs = flag_inputs(cells)
    families = {}
    for primary in list(PRIMARY) + [None]:
        for secondary in list(SECONDARY) + [None]:
            if primary is None and secondary is None:
                continue
            best = V.best_rule(rule_candidates(inputs, primary, secondary), failed)
            name = " + ".join(x for x in (primary, secondary) if x)
            families[name] = {"thresholds": 1 if (primary is None or secondary is None) else 2, **best}
    top = max(f["f1"] for f in families.values())
    simple = {k: f for k, f in families.items() if f["thresholds"] == 1}
    best_simple = max(simple, key=lambda k: simple[k]["f1"])
    chosen = best_simple if simple[best_simple]["f1"] >= top - PARSIMONY else max(families, key=lambda k: families[k]["f1"])
    return {"chosen": chosen, "rule": families[chosen]["rule"], "families": families}


def thin(points: list, keep: int = 300) -> list:
    """A curve with at most ``keep`` points, evenly spaced along it, ends kept. Only what is drawn is thinned:
    the area under each curve is computed from every point."""
    if len(points) <= keep:
        return points
    index = np.unique(np.round(np.linspace(0, len(points) - 1, keep)).astype(int))
    return [points[i] for i in index]


def flag_metrics(cells: list, shipped: bool = True) -> dict:
    """The flag the engine ships, and each ingredient on its own, scored as classifiers.

    ``shipped=False`` is for cells labelled with the old flag: the comparisons with the current
    score and its floors are then left out."""
    fail = failures(cells)
    ess = np.array([c["ess"] for c in cells])
    clipped = np.array([c["clipped_share"] for c in cells])
    rse = np.array([np.inf if c["rse"] is None else c["rse"] for c in cells])
    rse_ipw = np.array([np.inf if c.get("rse_ipw") is None else c["rse_ipw"] for c in cells])
    level = np.array([c["flag"] for c in cells])
    out = {"n": len(cells), "failure_rates": {k: V.rate(v, LEVEL) for k, v in fail.items()},
           "levels": {lv: int(np.sum(level == lv)) for lv in ("reliable", "caution", "unreliable")}}
    if shipped:
        # What the floors that were not calibrated change, against the calibrated score by itself.
        by_score = np.array([score_only_level(c) for c in cells])
        out["levels_by_score_alone"] = {lv: int(np.sum(by_score == lv)) for lv in ("reliable", "caution", "unreliable")}
        out["moved_by_floors"] = {f"{a} to {b}": int(np.sum((by_score == a) & (level == b)))
                                  for a in ("reliable", "caution", "unreliable")
                                  for b in ("reliable", "caution", "unreliable") if a != b}
        out["flagged_by_floors_alone"] = int(np.sum((level != "reliable") & (by_score == "reliable")))
    # Whose standard error does the score predict? Each estimator's own bootstrap standard error, as a share
    # of its value, over the score. About 1 means the score describes that estimator.
    out["bootstrap_se_over_predicted"] = {}
    if all("se" in c for c in cells):
        for key in ("ipw", "snipw", "dr"):
            se = np.array([np.nan if c["se"].get(key) is None else c["se"][key] for c in cells], dtype=float)
            value = np.abs(arrays(cells, key)[0][:, 0])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = se / value / rse
            ratio = ratio[np.isfinite(ratio)]
            if ratio.size:
                out["bootstrap_se_over_predicted"][key] = {
                    "n": int(ratio.size), "median": float(np.median(ratio)),
                    "p10": float(np.quantile(ratio, 0.10)), "p90": float(np.quantile(ratio, 0.90))}
        # And IPW's own bootstrap standard error over IPW's own predicted one, which should be about 1.
        se = np.array([np.nan if c["se"].get("ipw") is None else c["se"]["ipw"] for c in cells], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = se / np.abs(arrays(cells, "ipw")[0][:, 0]) / rse_ipw
        ratio = ratio[np.isfinite(ratio)]
        if ratio.size:
            out["ipw_bootstrap_se_over_its_own_prediction"] = {
                "n": int(ratio.size), "median": float(np.median(ratio)),
                "p10": float(np.quantile(ratio, 0.10)), "p90": float(np.quantile(ratio, 0.90))}
        # For a 0/1 reward with rate p, IPW's standard error is about sqrt(1 / (1 - p)) times the score:
        # it also carries the spread of the weights, which SNIPW divides out.
        rate = np.array([c["logged_mean"] for c in cells], dtype=float)
        rate = rate[(rate > 0) & (rate < 1)]
        if rate.size:
            out["ipw_factor_expected"] = float(np.median(np.sqrt(1.0 / (1.0 - rate))))
    green = level == "reliable"
    out["not_flagged"] = {"n": int(green.sum()), "any_fails": int(np.sum(green & fail["any"])),
                          "only_ipw_fails": int(np.sum(green & fail["any"] & ~fail["robust"])),
                          "snipw_or_dr_fails": int(np.sum(green & fail["robust"]))}
    out["flagged_vs_any"] = V.confusion(level != "reliable", fail["any"], LEVEL)
    out["unreliable_vs_robust"] = V.confusion(level == "unreliable", fail["robust"], LEVEL)
    out["flagged_vs"] = {k: V.confusion(level != "reliable", fail[k], LEVEL) for k in ("ipw", "snipw", "dr", "robust")}
    out["unreliable_vs"] = {k: V.confusion(level == "unreliable", fail[k], LEVEL) for k in ("ipw", "snipw", "dr", "any")}
    out["by_level"] = {lv: {k: V.rate(fail[k][level == lv], LEVEL) for k in ("ipw", "snipw", "dr", "any", "robust")}
                       for lv in ("reliable", "caution", "unreliable")}
    out["scores"] = {}
    for target in ("any", "robust", "ipw", "snipw", "dr"):
        out["scores"][target] = {
            "ess": {"auc": V.auc(-ess, fail[target]), "average_precision": V.average_precision(-ess, fail[target])},
            "predicted_relative_se": {"auc": V.auc(rse, fail[target]),
                                      "average_precision": V.average_precision(rse, fail[target])},
            "predicted_relative_se_ipw": {"auc": V.auc(rse_ipw, fail[target]),
                                          "average_precision": V.average_precision(rse_ipw, fail[target])},
            "clipped_share": {"auc": V.auc(clipped, fail[target]),
                              "average_precision": V.average_precision(clipped, fail[target])},
        }
    out["pr_curves"] = {
        target: {"ess": thin([{"ess_at_most": -p["threshold"], **{k: p[k] for k in ("precision", "recall", "flagged_share")}}
                              for p in V.pr_curve(-ess, fail[target])]),
                 "predicted_relative_se": thin([{"relative_se_at_least": p["threshold"],
                                                 **{k: p[k] for k in ("precision", "recall", "flagged_share")}}
                                                for p in V.pr_curve(rse, fail[target])]),
                 "predicted_relative_se_ipw": thin([{"relative_se_at_least": p["threshold"],
                                                     **{k: p[k] for k in ("precision", "recall", "flagged_share")}}
                                                    for p in V.pr_curve(rse_ipw, fail[target])]),
                 "clipped_share": thin([{"clipped_share_at_least": p["threshold"],
                                         **{k: p[k] for k in ("precision", "recall", "flagged_share")}}
                                        for p in V.pr_curve(clipped, fail[target])])}
        for target in ("any", "robust")}
    return out


def version_metrics(cells: list, level_of) -> dict:
    """One version of the flag, given as a function from an evaluation to a level, on these evaluations."""
    level = np.array([level_of(c) for c in cells])
    fail = failures(cells)
    return {"levels": {lv: int(np.sum(level == lv)) for lv in ("reliable", "caution", "unreliable")},
            "flagged_vs_any": V.confusion(level != "reliable", fail["any"], LEVEL),
            "unreliable_vs_robust": V.confusion(level == "unreliable", fail["robust"], LEVEL),
            "robust_by_level": {lv: V.rate(fail["robust"][level == lv], LEVEL) for lv in ("reliable", "caution", "unreliable")}}


def first_version_metrics(cells: list) -> dict:
    """The flag's first calibrated version on these evaluations."""
    return version_metrics(cells, first_flag_level)


def earlier_versions(cells: list) -> dict:
    """The flag as uploaded and its two earlier calibrated versions, on the same evaluations as the shipped one."""
    return {"uploaded": version_metrics(cells, old_flag_level), "first": version_metrics(cells, first_flag_level),
            "previous": version_metrics(cells, previous_flag_level)}


def calibrated_rules_out_of_sample(cells: list, calibration) -> dict:
    """Every candidate rule, at the threshold calibration gave it, on evaluations it was not chosen on.

    The table of rules in calibration.json is in-sample: each row's F1 is the best that rule can do on the
    evaluations its threshold was picked on. This is the same table scored somewhere else.
    """
    if not calibration:
        return None
    inputs, fail = flag_inputs(cells), failures(cells)
    out = {}
    for level, spec in calibration["flag"]["levels"].items():
        rules = {}
        for name, family in spec["families"].items():
            rules[name] = {"thresholds": family["thresholds"], "rule": family["rule"],
                           **V.confusion(apply_rule(family["rule"], inputs), fail[spec["target"]], LEVEL)}
        out[level] = {"target": spec["target"], "chosen": spec["chosen"], "rules": rules}
    return out


# ------------------------------------------------------------------------------ experiments
def calibrate(args) -> dict:
    """Everything that is chosen: the clipping rule and the flag's thresholds. Calibration seeds only."""
    rng = np.random.default_rng(1)
    jobs = [(s, {}, False, False, True) for s in seeds(CALIBRATION_SEEDS, args.seeds)]
    runs = run_pool(loop_worker, jobs, args.workers, "calibration: feedback loop")
    cells = [c for r in runs for c in r["new"]]

    # ---- 1. the clipping rule: coverage of the DR interval at least 94% overall and 93% in every refit
    #         round; among the rules that pass, the narrowest interval. (The criterion was written after
    #         these calibration seeds had been explored with the same five caps. It is calibration data, so
    #         nothing reported was touched, but it is not a rule fixed before looking.)
    clip_rows = {}
    for name in CLIP_CANDIDATES:
        rows = [(row["round"], row["truth"], *row["rules"][name]) for r in runs for row in r["clip_study"]]
        a = np.array(rows, dtype=float)
        covers = (a[:, 3] <= a[:, 1]) & (a[:, 1] <= a[:, 4])
        by_round = {int(k): float(covers[a[:, 0] == k].mean()) for k in np.unique(a[:, 0])}
        clip_rows[name] = {"coverage": V.rate(covers, LEVEL), "coverage_by_round": by_round,
                           "min_round_coverage": min(by_round.values()), "mean_width": float(np.mean(a[:, 4] - a[:, 3])),
                           "rmse": V.rmse(a[:, 2] - a[:, 1]),
                           "mean_relative_error": float(np.mean(np.abs(a[:, 2] - a[:, 1]) / a[:, 1]))}
        clip_rows[name]["passes"] = bool(clip_rows[name]["coverage"]["rate"] >= 0.94 and
                                         clip_rows[name]["min_round_coverage"] >= 0.93)
    passing = [k for k, v in clip_rows.items() if v["passes"]]
    chosen_clip = min(passing, key=lambda k: clip_rows[k]["mean_width"]) if passing else None

    # ---- 2. the flag's thresholds, by highest F1, over several log sizes and reward rates pooled.
    #         Caution answers "will IPW, SNIPW or DR miss by more than 5%?";
    #         unreliable answers "will SNIPW or DR, the estimators the claim rests on, miss?".
    flag_seeds = seeds(FLAG_CALIBRATION_SEEDS, args.seeds)
    by_condition = {}
    for name, overrides in FLAG_CONDITIONS.items():
        if overrides == {"n_rounds": cells[0]["n"]}:
            by_condition[name] = [c for c in cells if c["seed"] in set(flag_seeds)]
            continue
        runs_here = run_pool(loop_worker, [(s, overrides, False, False, False) for s in flag_seeds], args.workers,
                             f"calibration: flag, {name}")
        by_condition[name] = [c for r in runs_here for c in r["new"]]
    pooled, where = [], []
    for name, group in by_condition.items():
        pooled += group
        where += [name] * len(group)
    where = np.array(where)
    fail = failures(pooled)
    inputs = flag_inputs(pooled)
    chosen = {}
    for level, target in (("caution", "any"), ("unreliable", "robust")):
        picked = choose_rule(pooled, fail[target])
        flagged = apply_rule(picked["rule"], inputs)
        chosen[level] = {
            "target": target, "failure_rate": float(fail[target].mean()), **picked,
            "by_condition": {name: V.confusion(flagged[where == name], fail[target][where == name], LEVEL)
                             for name in by_condition},
        }
    scores = {target: {name: V.auc(inputs[spec[0]] * (-1 if spec[1] == "below" else 1), fail[target])
                       for name, spec in {**PRIMARY, **SECONDARY}.items()} for target in ("any", "robust")}
    conditions = {name: {"settings": FLAG_CONDITIONS[name], "evaluations": int(np.sum(where == name)),
                         "mean_reward_rate": float(np.mean([c["logged_mean"] for c in by_condition[name]])),
                         "median_ess": float(np.median([c["ess"] for c in by_condition[name]])),
                         "failure_rate": {k: float(v[where == name].mean()) for k, v in fail.items()}}
                  for name in by_condition}

    return {
        "seeds": {"first": CALIBRATION_SEEDS[0], "count": len(jobs)}, "evaluations": len(cells),
        "clip_rule": {"candidates": clip_rows, "chosen": chosen_clip,
                      "criterion": "DR interval coverage >= 94% overall and >= 93% in every refit round; "
                                   "then the narrowest mean width"},
        "flag": {"conditions": conditions, "seeds": {"first": FLAG_CALIBRATION_SEEDS[0], "count": len(flag_seeds)},
                 "evaluations": len(pooled), "levels": chosen, "auc": scores,
                 "criterion": f"highest F1 over all conditions pooled; one threshold unless a second adds more than {PARSIMONY}"},
        "estimators": {k: estimator_summary(cells, k, rng) for k in ESTIMATORS},
        "dependence_between_rounds": dependence(cells),
    }


def dependence(cells: list) -> dict:
    """Do the doubly robust errors of one seed's refit rounds move together?"""
    by_seed = {}
    for c in cells:
        by_seed.setdefault(c["seed"], {})[c["round"]] = c["est"]["dr"][0] - c["truth"]
    rounds = sorted({c["round"] for c in cells})
    table = np.array([[v[r] for r in rounds] for v in by_seed.values() if len(v) == len(rounds)])
    if table.shape[1] < 2:
        return {}
    corr = np.corrcoef(table.T)
    off = corr[np.triu_indices(len(rounds), 1)]
    return {"mean_correlation": float(off.mean()), "min_correlation": float(off.min()),
            "max_correlation": float(off.max()),
            "adjacent_rounds": float(np.mean([corr[i, i + 1] for i in range(len(rounds) - 1)]))}


def pooled_summary(runs: list) -> dict:
    out = {}
    for scheme in BLOCK_SCHEMES:
        out[scheme] = {}
        for key in ("ipw", "snipw", "dr", "dros"):
            a = np.array([[r["pooled"]["truth"], *r["pooled"]["schemes"][scheme][key]] for r in runs])
            covers = (a[:, 2] <= a[:, 0]) & (a[:, 0] <= a[:, 3])
            out[scheme][key] = {"coverage": V.rate(covers, LEVEL), "mean_width": float(np.mean(a[:, 3] - a[:, 2])),
                                "rmse": V.rmse(a[:, 1] - a[:, 0])}
    return out


def naive_vs_dr(args, spec, with_old: bool) -> dict:
    rng = np.random.default_rng(2)
    runs = run_pool(lab_worker, [(s, {}, with_old) for s in seeds(spec, args.seeds)], args.workers,
                    f"naive against DR, seeds from {spec[0]}")
    out = {"seeds": {"first": spec[0], "count": len(runs)}}
    for label in (("new", "old") if with_old else ("new",)):
        cells = [r[label] for r in runs]
        truth = np.array([c["truth"] for c in cells])
        groups = np.array([c["seed"] for c in cells])
        block = {"mean_truth": float(truth.mean()),
                 "estimators": {k: estimator_summary(cells, k, rng) for k in ESTIMATORS}}
        naive = np.abs(arrays(cells, "naive")[0][:, 0] - truth)
        dr = np.abs(arrays(cells, "dr")[0][:, 0] - truth)
        block["paired"] = {
            "mean_gap_naive_minus_dr": V.group_bootstrap(groups, lambda i: np.mean(naive[i] - dr[i]), rng=rng),
            "dr_closer_than_naive": V.rate(dr < naive, LEVEL),
            "wilcoxon_p": float(wilcoxon(naive, dr, alternative="greater").pvalue),
        }
        # Lift: did each method call the change correctly? The true lift here is close to zero.
        lifts = {}
        for key in ("naive", "dr"):
            lift = np.array([[np.nan if v is None else v for v in c["lift"][key]] for c in cells], dtype=float)
            true_lift = np.array([c["true_lift"] for c in cells])
            lifts[key] = {"claims_improvement": V.rate(lift[:, 1] > 0, LEVEL),
                          "interval_covers_true_lift": V.rate((lift[:, 1] <= true_lift) & (true_lift <= lift[:, 2]), LEVEL),
                          "mean_lift": float(lift[:, 0].mean())}
        block["lift"] = {**lifts, "mean_true_lift": float(np.mean([c["true_lift"] for c in cells]))}
        # How far do 20-seed averages move? This is the yardstick for the pilot comparison.
        blocks = [slice(i, i + 20) for i in range(0, len(cells) - 19, 20)]
        block["twenty_seed_blocks"] = {
            "count": len(blocks),
            "truth": [float(truth[b].mean()) for b in blocks],
            "naive_off_by": [float(naive[b].mean()) for b in blocks],
            "dr_off_by": [float(dr[b].mean()) for b in blocks],
        }
        out[label] = block
    return out


def feedback_loop(args, spec, *, with_old=True, with_pooled=True, overrides=None, label="feedback loop",
                  calibration=None) -> dict:
    rng = np.random.default_rng(3)
    jobs = [(s, overrides or {}, with_old, with_pooled, False) for s in seeds(spec, args.seeds)]
    runs = run_pool(loop_worker, jobs, args.workers, f"{label}, seeds from {spec[0]}")
    out = {"seeds": {"first": spec[0], "count": len(runs)}}
    for name in (("new", "old") if with_old else ("new",)):
        cells = [c for r in runs for c in r[name]]
        if name == "old":
            for c in cells:
                c["flag"] = old_flag_level(c)
        out[name] = {
            "evaluations": len(cells),
            "estimators": {k: estimator_summary(cells, k, rng) for k in ESTIMATORS},
            "flag": flag_metrics(cells, shipped=(name == "new")),
            "dependence_between_rounds": dependence(cells),
            "mean_ess_ratio_by_round": {int(r): float(np.mean([c["ess_ratio"] for c in cells if c["round"] == r]))
                                        for r in sorted({c["round"] for c in cells})},
            "mean_clip": float(np.mean([c["clip"] for c in cells if c["clip"] is not None])),
        }
        if name == "new":
            out[name]["flag"]["versions"] = earlier_versions(cells)
            out[name]["flag"]["calibrated_rules"] = calibrated_rules_out_of_sample(cells, calibration)
            # How much DR with shrinkage shrinks: the level SLOPE chose, counted over the evaluations.
            levels = ["none" if c["lam"] is None else f"{c['lam']:g}" for c in cells]
            out[name]["shrinkage_levels"] = {lv: levels.count(lv) for lv in sorted(set(levels), key=lambda s: (s == "none", float(s) if s != "none" else 0.0))}
    if with_pooled:
        out["pooled_over_rounds"] = pooled_summary(runs)
        if with_old:                 # the same comparison at the earlier settings, where the 86% came from
            out["pooled_over_rounds_old_settings"] = pooled_summary([{"pooled": r["pooled_old"]} for r in runs])
    return out


def gamma_study(args, spec) -> dict:
    out = {"seeds": {"first": spec[0], "count": len(seeds(spec, args.seeds))}, "thresholds": GAMMA_THRESHOLDS, "levels": {}}
    for name, overrides in GAMMA_LEVELS.items():
        extra = {"gamma_max": 6.0} if name == "strong" else {}
        records = run_pool(gamma_worker, [(s, {**overrides, **extra}) for s in seeds(spec, args.seeds)], args.workers,
                           f"Γ analysis, {name} confounding")
        cap = 50.0
        critical = np.array([cap if r["critical"] is None else r["critical"] for r in records])
        needed = np.array([np.nan if r["needed"] is None else r["needed"] for r in records])
        planted_max = np.array([r["planted"]["max"] for r in records])
        planted_p95 = np.array([r["planted"]["p95"] for r in records])
        real = np.array([bool(r["lift_is_real"]) for r in records])
        significant = np.array([r["lift_significant"] for r in records])
        level = {
            "datasets": len(records), **overrides,
            "critical_gamma": {q: float(np.quantile(critical, p)) for q, p in
                               (("p05", .05), ("p25", .25), ("median", .5), ("p75", .75), ("p95", .95))},
            "critical_gamma_mean": float(critical.mean()),
            "warns_at_or_below": {str(t): V.rate(critical <= t, LEVEL) for t in GAMMA_THRESHOLDS},
            "warns_at_or_below_when_lift_is_real": {str(t): V.rate(critical[real] <= t, LEVEL) for t in GAMMA_THRESHOLDS},
            "not_significant_even_without_confounding": V.rate(~significant, LEVEL),
            "apparent_lift_is_real": V.rate(real, LEVEL),
            "mean_abs_apparent_lift": float(np.mean([abs(r["apparent_lift"]) for r in records])),
            "planted_gamma_max_median": float(np.median(planted_max)),
            "planted_gamma_p95_median": float(np.median(planted_p95)),
            "needed_gamma_median": float(np.nanmedian(needed)) if np.isfinite(needed).any() else None,
            "triggered_below_planted_max": V.rate(critical <= planted_max, LEVEL),
            "triggered_over_planted_max_median": float(np.median(critical / planted_max)),
            "bound_contains_truth_at_planted_max": V.rate([r["checks_contain_truth"][2] for r in records], LEVEL),
            "dr_interval_covers_truth": V.rate([bool(r["dr_covers"]) for r in records], LEVEL),
            "outcomes": {k: int(sum(r["outcome"] == k for r in records)) for k in
                         ("real_and_certified", "real_but_uncertifiable", "artefact_and_warned", "artefact_and_missed",
                          "nothing_to_test")},
            "critical_values": [float(v) for v in critical],
        }
        out["levels"][name] = level
    return out


def stress_study(args, spec) -> dict:
    rng = np.random.default_rng(4)
    out = {"seeds": {"first": spec[0], "count": len(seeds(spec, args.seeds))}, "base": STRESS_BASE, "scenarios": {}}
    for name, overrides in STRESS_SCENARIOS.items():
        cells = run_pool(stress_worker, [(s, overrides) for s in seeds(spec, args.seeds)], args.workers, f"stress: {name}")
        level = np.array([c["flag"] for c in cells])
        out["scenarios"][name] = {
            "settings": overrides, "mean_truth": float(np.mean([c["truth"] for c in cells])),
            "mean_true_lift": float(np.mean([c["true_lift"] for c in cells])),
            "mean_ess_ratio": float(np.mean([c["ess_ratio"] for c in cells])),
            "mean_weight": float(np.mean([c["mean_weight"] for c in cells])),
            "estimators": {k: {key: value for key, value in estimator_summary(cells, k, rng).items()
                               if key in ("rmse", "bias", "mean_relative_error", "failure", "coverage", "mean_width")}
                           for k in ("dm", "ipw", "snipw", "dr", "dros")},
            "flag": {"flagged": V.rate(level != "reliable", LEVEL), "unreliable": V.rate(level == "unreliable", LEVEL)},
        }
    return out


def report(args) -> dict:
    results = {"settings": {"failure_threshold": FAILURE, "level": LEVEL, "old_settings": OLD_SETTINGS,
                            "old_flag": OLD_FLAG, "current_flag": current_flag_thresholds()}}
    results["naive_vs_dr"] = {"reporting": naive_vs_dr(args, REPORTING_SEEDS, with_old=True),
                              "old_seeds": naive_vs_dr(args, OLD_SEEDS, with_old=True)}
    calibration_file = args.out / "calibration.json"
    calibration = json.loads(calibration_file.read_text()) if calibration_file.exists() else None
    results["feedback_loop"] = {"reporting": feedback_loop(args, REPORTING_SEEDS, calibration=calibration),
                                "old_seeds": feedback_loop(args, OLD_SEEDS, with_pooled=False)}
    # The flag in every condition, on seeds nothing was chosen on.
    results["flag_transfer"] = flag_transfer(args, calibration)
    results["gamma"] = gamma_study(args, REPORTING_SEEDS)
    results["stress"] = stress_study(args, REPORTING_SEEDS)
    return results


def flag_transfer(args, calibration=None) -> dict:
    """The shipped flag in every condition, on seeds nothing was chosen on."""
    spec = TRIAL_FLAG_SEEDS if args.seeds else TRANSFER_SEEDS          # a trial never touches the real set
    out = {"seeds": {"first": spec[0], "count": len(seeds(spec, args.seeds))}, "conditions": {}}
    everything = []
    for name, overrides in {**FLAG_CONDITIONS, **UNSEEN_CONDITIONS}.items():
        runs = run_pool(loop_worker, [(s, overrides, False, False, False) for s in seeds(spec, args.seeds)],
                        args.workers, f"flag on fresh seeds, {name}")
        cells = [c for r in runs for c in r["new"]]
        everything += cells
        metrics = flag_metrics(cells)
        block = {k: metrics[k] for k in metrics if k != "pr_curves"}
        block["calibrated_rules"] = calibrated_rules_out_of_sample(cells, calibration)
        block["calibrated_on"] = name in FLAG_CONDITIONS
        block["mean_reward_rate"] = float(np.mean([c["logged_mean"] for c in cells]))
        block["median_ess"] = float(np.median([c["ess"] for c in cells]))
        # For comparison: the flag's first version, a share of the log chosen at 5,000 rounds only.
        block["versions"] = earlier_versions(cells)
        out["conditions"][name] = block
    pooled = flag_metrics(everything)
    pooled["versions"] = earlier_versions(everything)
    pooled["calibrated_rules"] = calibrated_rules_out_of_sample(everything, calibration)
    # The same 100 seeds run in every condition, so the pooled evaluations are not independent draws.
    # Intervals from resampling whole seeds, to set beside the exact ones.
    rng = np.random.default_rng(5)
    groups = np.array([c["seed"] for c in everything])
    level = np.array([c["flag"] for c in everything])
    fail = failures(everything)

    def share(mask_fail, mask_level):
        def stat(i):
            inside = mask_level[i]
            return float(np.mean(mask_fail[i][inside])) if inside.any() else np.nan
        return V.group_bootstrap(groups, stat, rng=rng, n_boot=1000)
    pooled["by_level_by_seed"] = {lv: {k: share(fail[k], level == lv) for k in ("robust", "any")}
                                  for lv in ("reliable", "caution", "unreliable")}
    out["all_conditions"] = pooled
    return out


ONLY_BLOCKS = ("stress", "pooled_old")


def current_flag_thresholds() -> dict:
    from causalguard.engine import diagnostics as d
    return {k: getattr(d, k) for k in dir(d) if k.isupper() and isinstance(getattr(d, k), (int, float, type(None)))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("calibrate", "report", "figures"))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--seeds", type=int, help="use only the first N seeds of each set (for a quick trial)")
    parser.add_argument("--only", choices=ONLY_BLOCKS, help="with report: recompute this block alone and leave the rest "
                        "of validation.json as it is (the flag's reporting seeds are then not run again)")
    args = parser.parse_args(argv)
    if args.seeds and args.stage != "figures" and args.out.resolve() == (ROOT / "results").resolve():
        parser.error("--seeds is for trial runs: give them their own --out so they cannot overwrite results/")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.stage == "calibrate":
        results = calibrate(args)
        path = args.out / "calibration.json"
    elif args.stage == "report" and args.only:
        path = args.out / "validation.json"
        results = json.loads(path.read_text())
        if args.only == "stress":
            results["stress"] = stress_study(args, REPORTING_SEEDS)
        else:                                                       # the pooled bootstrap at the earlier settings
            runs = run_pool(pooled_old_worker, seeds(REPORTING_SEEDS, args.seeds), args.workers,
                            "pooled bootstrap at the earlier settings")
            assert args.seeds or results["feedback_loop"]["reporting"]["seeds"]["count"] == len(runs)
            results["feedback_loop"]["reporting"]["pooled_over_rounds_old_settings"] = pooled_summary(runs)
        results.setdefault("blocks_recomputed_alone", [])
        if args.only not in results["blocks_recomputed_alone"]:
            results["blocks_recomputed_alone"].append(args.only)
    elif args.stage == "report":
        results = report(args)
        path = args.out / "validation.json"
    else:
        from validation_report import write_report        # figures and tables only: no new numbers
        write_report(args.out)
        return 0
    if not (args.stage == "report" and args.only):
        results["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {path} in {time.perf_counter() - started:.0f} s", file=sys.stderr)
    if args.stage == "calibrate":
        print(json.dumps({"clip_rule": results["clip_rule"]["chosen"],
                          "flag": {k: {"chosen": v["chosen"], "rule": v["rule"]} for k, v in results["flag"]["levels"].items()}},
                         indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
