"""The evaluation plan: many seeds, every metric the abstract lists.

* relative error and RMSE over 20+ seeds
* interval coverage and width
* Spearman rank correlation across candidate policies (does the estimator pick the right winner?)
* error growth across deployment rounds
* a test of whether the reliability flag predicts when an estimate fails

A rate measured on a finite number of evaluations is reported with its exact (Clopper-Pearson)
interval; averages over evaluations get an interval from resampling whole seeds. The numbers
quoted in RESULTS.md come from ``scripts/run_validation.py``, which runs this same loop on 200
seeds that no threshold was chosen on.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.stats import rankdata

from . import validation
from .diagnostics import FLAG_LABELS
from .estimators import ESTIMATOR_INFO, ESTIMATOR_ORDER
from .simulation import ProgressFn, _noop, simulate, stream

STAGES = [
    ("seeds", "Run every seed through the closed loop"),
    ("aggregate", "Aggregate error, coverage and rank metrics"),
    ("claims", "Test the abstract's claims"),
]

FLAG_LEVELS = ["reliable", "caution", "unreliable"]
WEIGHTING_KEYS = ["ipw", "snipw", "dr"]
ROBUST_KEYS = ["snipw", "dr"]         # the estimators the abstract's claim rests on


def _interval(ci: dict) -> List[float]:
    return [ci["low"], ci["high"]]


def _mean(values) -> Optional[float]:
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Probability that a failing cell has a higher score than a passing one."""
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def run_benchmark(cfg: dict, progress: ProgressFn = _noop,
                  should_stop: Callable[[], bool] = lambda: False) -> dict:
    started = time.perf_counter()
    n_seeds, first_seed = int(cfg["n_seeds"]), int(cfg["seed"])
    n_rounds = int(cfg["n_deployments"])
    threshold = float(cfg["failure_threshold"])
    sim_cfg = dict(cfg)
    sim_cfg["mode"] = "closed_loop" if n_rounds > 1 else "before_after"
    sim_cfg.setdefault("refit_memory", "all")

    cells: List[dict] = []
    for i in range(n_seeds):
        if should_stop():
            break
        seed = first_seed + i
        progress("seeds", 0.9 * i / n_seeds, f"Seed {i + 1} of {n_seeds}")
        for r in simulate(sim_cfg, seed=seed, rank=True):
            by_key = {e["key"]: e for e in r["estimates"]}
            cells.append({
                "seed": seed,
                "round": r["round"],
                "truth": r["truth"]["target"],
                "true_lift": r["truth"]["lift"],
                "context_shift": r["context_shift"],
                "ess_ratio": r["diagnostics"]["ess_ratio"],
                "clipped_share": r["diagnostics"]["clipped_share"],
                "flag": r["diagnostics"]["flag"]["level"],
                "error": {k: by_key[k]["error"] for k in ESTIMATOR_ORDER},
                "relative_error": {k: by_key[k]["relative_error"] for k in ESTIMATOR_ORDER},
                "covers": {k: by_key[k]["covers"] for k in ESTIMATOR_ORDER},
                "width": {k: by_key[k]["width"] for k in ESTIMATOR_ORDER},
                "lift_error": {k: by_key[k]["lift_error"] for k in ESTIMATOR_ORDER},
                "spearman": r["ranking"]["spearman"],
                "picks_winner": r["ranking"]["picks_winner"],
            })
    if not cells:
        raise RuntimeError("The benchmark was stopped before any seed finished.")

    progress("aggregate", 0.92, "Aggregating metrics")
    rounds_seen = sorted({c["round"] for c in cells})
    groups = np.array([c["seed"] for c in cells])
    rng = stream(first_seed, 29)
    estimators = []
    for key in ESTIMATOR_ORDER:
        info = ESTIMATOR_INFO[key]
        errors = np.array([c["error"][key] for c in cells])
        lift_errors = np.array([c["lift_error"][key] for c in cells])
        covers = [c["covers"][key] for c in cells if c["covers"][key] is not None]
        relative = np.array([c["relative_error"][key] for c in cells])
        coverage = validation.rate(covers, 0.95) if covers else None
        failure = validation.rate(relative > threshold, 0.95)
        row = {
            "key": key, "label": info["label"], "short": info["short"], "family": info["family"],
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "rmse_ci": _interval(validation.group_bootstrap(groups, lambda i: np.sqrt(np.mean(errors[i] ** 2)),
                                                            rng=rng, n_boot=500)),
            "bias": float(errors.mean()),
            "lift_rmse": float(np.sqrt(np.mean(lift_errors ** 2))),
            "mean_relative_error": _mean([c["relative_error"][key] for c in cells]),
            "coverage": coverage["rate"] if coverage else None,
            "coverage_ci": [coverage["low"], coverage["high"]] if coverage else None,
            "mean_width": _mean([c["width"][key] for c in cells]),
            "spearman": _mean([c["spearman"].get(key) for c in cells]) if key != "naive" else None,
            "spearman_ci": None, "picks_winner_ci": None,
            "picks_winner": (float(np.mean([c["picks_winner"][key] for c in cells]))
                             if key != "naive" else None),
            "failure_rate": failure["rate"], "failure_ci": [failure["low"], failure["high"]],
            "rmse_by_round": [], "relative_error_by_round": [], "coverage_by_round": [],
        }
        if key != "naive":
            rho = np.array([np.nan if c["spearman"].get(key) is None else c["spearman"][key] for c in cells])
            row["spearman_ci"] = _interval(validation.group_bootstrap(groups, lambda i: np.nanmean(rho[i]),
                                                                      rng=rng, n_boot=500))
            picks = validation.rate([c["picks_winner"][key] for c in cells], 0.95)
            row["picks_winner_ci"] = [picks["low"], picks["high"]]
        for rd in rounds_seen:
            sub = [c for c in cells if c["round"] == rd]
            e = np.array([c["error"][key] for c in sub])
            row["rmse_by_round"].append(float(np.sqrt(np.mean(e ** 2))))
            row["relative_error_by_round"].append(_mean([c["relative_error"][key] for c in sub]))
            hits = [c["covers"][key] for c in sub if c["covers"][key] is not None]
            row["coverage_by_round"].append(float(np.mean(hits)) if hits else None)
        estimators.append(row)

    rounds = []
    for rd in rounds_seen:
        sub = [c for c in cells if c["round"] == rd]
        rounds.append({
            "round": rd,
            "cells": len(sub),
            "mean_ess_ratio": float(np.mean([c["ess_ratio"] for c in sub])),
            "mean_truth": float(np.mean([c["truth"] for c in sub])),
            "context_shift": float(np.mean([c["context_shift"] for c in sub])),
            "flags": {lv: int(sum(c["flag"] == lv for c in sub)) for lv in FLAG_LEVELS},
        })

    progress("claims", 0.97, "Testing the claims")
    flag_test = _flag_test(cells, threshold)
    by_key = {e["key"]: e for e in estimators}
    claims = _claims(by_key, flag_test, threshold, n_rounds)

    progress("claims", 1.0, "Done")
    return {
        "kind": "benchmark",
        "config": cfg,
        "stages": [{"key": k, "label": v} for k, v in STAGES],
        "n_seeds": len({c["seed"] for c in cells}),
        "n_rounds": len(rounds_seen),
        "n_cells": len(cells),
        "estimators": estimators,
        "rounds": rounds,
        "flag_test": flag_test,
        "claims": claims,
        "cells": [{
            "seed": c["seed"], "round": c["round"], "ess_ratio": c["ess_ratio"], "flag": c["flag"],
            "relative_error": {k: c["relative_error"][k] for k in ("ipw", "snipw", "dr", "dros")},
        } for c in cells],
        "summary": {
            "naive_rmse": by_key["naive"]["rmse"],
            "dr_rmse": by_key["dr"]["rmse"],
            "snipw_rmse": by_key["snipw"]["rmse"],
            "dr_coverage": by_key["dr"]["coverage"],
            "claims_supported": sum(c["status"] == "supported" for c in claims),
            "claims_total": len(claims),
            "seeds": len({c["seed"] for c in cells}),
            "rounds": len(rounds_seen),
        },
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


def _flag_test(cells: List[dict], threshold: float) -> dict:
    """Is an estimate more likely to fail when the gate flagged it?"""
    levels = []
    for lv in FLAG_LEVELS:
        sub = [c for c in cells if c["flag"] == lv]
        levels.append({
            "level": lv, "label": FLAG_LABELS[lv], "cells": len(sub),
            "failure_rate": {k: (float(np.mean([c["relative_error"][k] > threshold for c in sub])) if sub else None)
                             for k in WEIGHTING_KEYS},
            "mean_relative_error": {k: _mean([c["relative_error"][k] for c in sub]) for k in WEIGHTING_KEYS},
        })
    flagged = [c for c in cells if c["flag"] != "reliable"]
    clear = [c for c in cells if c["flag"] == "reliable"]

    def any_fail(c, keys=WEIGHTING_KEYS):
        return any(c["relative_error"][k] > threshold for k in keys)

    scores = np.array([1.0 - c["ess_ratio"] for c in cells])
    # The flag as a classifier. "Flagged" (caution or worse) is scored against any weighting-based
    # estimate failing; "unreliable" against SNIPW or DR failing, which is what each level was set for.
    is_flagged = [c["flag"] != "reliable" for c in cells]
    return {
        "threshold": threshold,
        "levels": levels,
        "flagged_cells": len(flagged),
        "clear_cells": len(clear),
        "flagged_failure_rate": float(np.mean([any_fail(c) for c in flagged])) if flagged else None,
        "clear_failure_rate": float(np.mean([any_fail(c) for c in clear])) if clear else None,
        "auc": {k: _auc(scores, np.array([c["relative_error"][k] > threshold for c in cells]))
                for k in WEIGHTING_KEYS},
        "confusion": validation.confusion(is_flagged, [any_fail(c) for c in cells]),
        "unreliable_confusion": validation.confusion([c["flag"] == "unreliable" for c in cells],
                                                     [any_fail(c, ROBUST_KEYS) for c in cells]),
    }


def _claims(by_key: Dict[str, dict], flag_test: dict, threshold: float, n_rounds: int) -> List[dict]:
    """The abstract's 'claim tested', split into three statements and checked against this run."""
    naive, dr, snipw = by_key["naive"], by_key["dr"], by_key["snipw"]
    where = "in the closed loop" if n_rounds > 1 else "on a single log"
    claims = []

    # "Misleads" means confidently wrong: an interval that usually excludes the truth, and a
    # larger error than the estimator it is being compared with.
    naive_cov, dr_cov = naive["coverage"], dr["coverage"]
    misleads = naive_cov is not None and naive_cov < 0.5 and naive["rmse"] > dr["rmse"]
    claims.append({
        "id": "naive-misleads",
        "statement": f"The naive number misleads {where}.",
        "status": "supported" if misleads else "not_supported",
        "evidence": (f"Before/after's interval contains the true value in {naive_cov:.0%} of evaluations, "
                     f"against {dr_cov:.0%} for doubly robust (95% exact interval "
                     f"{dr['coverage_ci'][0]:.0%} to {dr['coverage_ci'][1]:.0%}). Its RMSE is {naive['rmse']:.3f}; "
                     f"doubly robust's is {dr['rmse']:.3f}."),
    })

    near = (dr["mean_relative_error"] is not None and dr["mean_relative_error"] <= threshold
            and snipw["mean_relative_error"] is not None and snipw["mean_relative_error"] <= threshold)
    claims.append({
        "id": "dr-snipw-near-truth",
        "statement": "Doubly robust and self-normalized IPW stay near the truth.",
        "status": "supported" if near else "not_supported",
        "evidence": (f"Mean relative error is {dr['mean_relative_error']:.1%} for DR and "
                     f"{snipw['mean_relative_error']:.1%} for SNIPW, against a failure threshold of "
                     f"{threshold:.0%}."),
    })

    f_rate, c_rate = flag_test["flagged_failure_rate"], flag_test["clear_failure_rate"]
    if f_rate is None or c_rate is None or min(flag_test["flagged_cells"], flag_test["clear_cells"]) < 5:
        status = "not_testable"
        evidence = (f"{flag_test['flagged_cells']} evaluations were flagged and {flag_test['clear_cells']} "
                    "were not. Both groups need at least five to compare failure rates.")
    else:
        status = "supported" if f_rate >= c_rate + 0.10 else "not_supported"
        c = flag_test["confusion"]
        evidence = (f"A weighting-based estimate (IPW, SNIPW or DR) missed by more than {threshold:.0%} in "
                    f"{f_rate:.0%} of flagged evaluations and {c_rate:.0%} of unflagged ones. The flag was up "
                    f"in {c['flagged_share']:.0%} of evaluations and caught {c['recall']:.0%} of the misses.")
    claims.append({
        "id": "flag-predicts",
        "statement": "The reliability flag predicts failures.",
        "status": status,
        "evidence": evidence,
    })
    return claims
