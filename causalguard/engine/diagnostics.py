"""Data quality and overlap gate (stage 2 of the pipeline).

Before any estimate is read, these checks ask whether the logged data can
support it: are the propensities sane, do the importance weights leave enough
effective sample, and is the new policy asking about actions the old one
almost never took?

The checks inform reliability. They do not guarantee validity.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

# Thresholds for the reliability flag. They are chosen on one set of seeds and scored on another.
#
# Source: ``python scripts/run_validation.py calibrate`` -> results/calibration.json
# (seeds 20000-20099: 100 seeds, five refit rounds each, in eight conditions pooled: 1,000 to
# 20,000 logged rounds per period, and reward rates of about 0.8, 0.55 and 0.35; 4,000
# evaluations; weights capped at sqrt(n)). An estimate "fails" when it misses the true value by
# more than 5%. Each threshold is the candidate rule with the highest F1 on those evaluations;
# tests/test_results_consistency.py fails if these constants and that file ever disagree.
#
#   caution      IPW's predicted relative standard error above 5%
#                target: IPW, SNIPW or DR fails. At 5%, a 5% miss is a one-standard-error event
#                for IPW, the least steady of the three.
#   unreliable   SNIPW's and DR's predicted relative standard error above 4.25%
#                target: SNIPW or DR fails, the two estimators the project's claim rests on.
#
# The two scores are worked out before any estimate is read (see ``predicted_relative_se`` and
# ``predicted_relative_se_ipw``): the weights say how many rounds are left, the rewards say how
# many are needed, and IPW also pays for the spread of the weights themselves. What the
# calibration settled, with the numbers in RESULTS.md, section 3:
#   * Effective sample size as a share of the log does not carry over between log sizes.
#   * A count of effective rounds carries over between log sizes but not between reward rates:
#     the same 400 rounds are ample when most rounds are rewarded and far too few when few are,
#     which is the case on click logs.
#   * One score for both levels (SNIPW's and DR's) under-warns for IPW, whose error is about
#     twice as large when four rounds in five are rewarded.
#   * The clipped-weight share is reported beside the flag but does not move it: added to either
#     score it raised F1 by less than 0.01.
#
# How the flag scores on seeds it was not chosen on, including conditions it never saw, is in
# RESULTS.md. A miss of more than 5% is partly chance, so no gate can call each one; the flag
# raises the odds, it does not decide. The flag reads variance. It cannot see bias: wrong
# propensities, a wrong reward model or a hidden confounder leave it green.
RELATIVE_SE_IPW_CAUTION = 0.05
RELATIVE_SE_UNRELIABLE = 0.0425
# Used only when the rewards are not given or average exactly zero, so that neither score exists:
# the same calibration's best thresholds on the count of effective rounds.
ESS_CAUTION = 700.0
ESS_UNRELIABLE = 375.0

# Not calibrated: floors for failure modes the calibration runs do not contain (propensities that
# do not average out, a policy asking about actions the log never took, a handful of rounds carrying
# all the weight).
#
# The last one is the floor the original flag had. The score above is small whenever the rewards
# hardly vary, however few rounds carry the weight: with 99% of rounds rewarded, 20 effective
# rounds score 2.2%. SNIPW is then steady, because every reward it averages is nearly the same,
# but IPW does not divide by the weight total and is as unsteady as the weights. Below 100
# effective rounds nothing is called reliable.
ESS_ABSOLUTE_UNRELIABLE = 100.0
# Also the original flag's: the share of weights above the cap. Under the automatic cap (the square root of
# the number of rounds) that share is tiny and adds nothing to the calibrated scores, so it does not move
# the flag there. A cap set tighter than the automatic one is another matter: the calibration never saw one,
# and what it cuts off biases IPW and DR towards zero by about as much. There the original rule applies.
TIGHT_CAP_CLIPPED_CAUTION = 0.001
TIGHT_CAP_CLIPPED_UNRELIABLE = 0.01
MEAN_WEIGHT_CAUTION = 0.10
MEAN_WEIGHT_UNRELIABLE = 0.30
UNSUPPORTED_CAUTION = 0.01
UNSUPPORTED_UNRELIABLE = 0.05
SUPPORT_FLOOR = 1e-3

WEIGHT_BIN_EDGES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, np.inf)

FLAG_LABELS = {"reliable": "Reliable", "caution": "Caution", "unreliable": "Unreliable"}
_ORDER = {"reliable": 0, "caution": 1, "unreliable": 2}


def effective_sample_size(w: np.ndarray) -> float:
    """(sum of weights)^2 / (sum of squared weights), computed on weights scaled by the largest one.

    The ratio does not depend on the scale, and scaling first keeps a weight of 1e200 (a recorded
    propensity of 1e-200) from overflowing when it is squared.
    """
    w = np.asarray(w, dtype=float)
    top = float(np.max(np.abs(w))) if w.size else 0.0
    if not np.isfinite(top) or top <= 0:
        return 0.0
    scaled = w / top
    denom = float(np.sum(scaled ** 2))
    return float(np.sum(scaled) ** 2 / denom) if denom > 0 else 0.0


def predicted_relative_se(ess: float, reward: Optional[np.ndarray]) -> Optional[float]:
    """How finely this log can pin a value down, before any estimate is read.

    A weighted average over ``ess`` effective rounds has a standard error of about
    sd(reward) / sqrt(ess). Divided by the size of the average reward, that is one standard
    error as a share of the value: 0.03 means "expect to be within about 3%, two times in three".
    It uses only the weights and the spread of the logged rewards, so it is known at the gate.

    This is the standard error of the self-normalised estimators, SNIPW and DR. IPW does not
    divide by the weight total, so its error also carries the spread of the weights themselves:
    about sqrt(1 + mean(reward)^2 / var(reward)) times this, which is twice as much when four
    rounds in five are rewarded and close to the same when rewards are rare.

    Returns ``None`` when the rewards are not given or average exactly zero.
    """
    if reward is None or ess <= 0:
        return None
    reward = np.asarray(reward, dtype=float)
    mean = float(reward.mean()) if reward.size else 0.0
    if not np.isfinite(mean) or mean == 0:
        return None
    return float(reward.std() / abs(mean) / np.sqrt(ess))


def predicted_relative_se_ipw(ess: float, n: int, reward: Optional[np.ndarray]) -> Optional[float]:
    """The same for IPW, which does not divide by the weight total.

    The mean of weight x reward over n rounds has variance sd(reward)^2 / ess + mean(reward)^2 * (1 / ess - 1 / n)
    when the weights average 1 and are unrelated to the rewards: the first term is what SNIPW and DR
    have, the second is the spread of the weights themselves, which SNIPW divides out and IPW keeps.
    As a share of the value, squared: ``predicted_relative_se ** 2 + 1 / ess - 1 / n``.
    """
    base = predicted_relative_se(ess, reward)
    if base is None or n <= 0:
        return None
    return float(np.sqrt(base ** 2 + max(1.0 / ess - 1.0 / n, 0.0)))


def weight_histogram(w: np.ndarray) -> List[dict]:
    """Share of rounds, and share of total weight, in doubling-width weight bins."""
    total = float(w.sum())
    out = []
    for lo, hi in zip(WEIGHT_BIN_EDGES[:-1], WEIGHT_BIN_EDGES[1:]):
        mask = (w >= lo) & (w < hi)
        label = f"{lo:g}–{hi:g}" if np.isfinite(hi) else f"{lo:g}+"
        out.append({
            "label": label,
            "from": float(lo),
            "to": None if not np.isfinite(hi) else float(hi),
            "share_of_rounds": float(mask.mean()),
            "share_of_weight": float(w[mask].sum() / total) if total > 0 else 0.0,
        })
    return out


def overlap_diagnostics(*, weights: np.ndarray, pscore: np.ndarray, clip: Optional[float],
                        target_probs: Optional[np.ndarray] = None,
                        logging_probs: Optional[np.ndarray] = None,
                        action: Optional[np.ndarray] = None,
                        n_actions: Optional[int] = None,
                        unsupported_mass: Optional[float] = None,
                        support_basis: Optional[str] = None,
                        reward: Optional[np.ndarray] = None) -> dict:
    """Summarise overlap between the logging policy and the policy being evaluated.

    Support is judged from ``target_probs`` (with ``logging_probs`` when the whole logging
    distribution is known, else with the actions seen in the log). A caller that has already
    reduced its data can pass ``unsupported_mass`` and ``support_basis`` instead.
    """
    w = np.asarray(weights, dtype=float)
    n = len(w)
    ess = effective_sample_size(w)
    total = float(w.sum())
    top = max(1, int(np.ceil(0.01 * n)))
    tail_share = float(np.sort(w)[-top:].sum() / total) if total > 0 else 0.0
    clipped_share = float(np.mean(w > clip)) if clip is not None else 0.0
    mean_w = float(w.mean())
    # Standard error of the mean weight, so a deviation from 1 is judged against noise.
    with np.errstate(over="ignore", invalid="ignore"):          # a weight too large to square: the spread is infinite
        se_mean_w = float(w.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    unsupported = unsupported_mass
    if unsupported is not None:
        support_basis = support_basis or "actions_observed"
    elif target_probs is not None and logging_probs is not None:
        # Synthetic world: the full logging distribution is known.
        unsupported = float(np.mean(np.sum(target_probs * (logging_probs < SUPPORT_FLOOR), axis=1)))
        support_basis = "logging_distribution"
    elif target_probs is not None and action is not None and n_actions:
        # Real logs: only the logged action's propensity is recorded, so fall back to
        # asking how much target mass sits on actions that never appear in the log.
        seen = np.zeros(n_actions, dtype=bool)
        seen[np.unique(action)] = True
        unsupported = float(np.mean(np.sum(target_probs[:, ~seen], axis=1))) if (~seen).any() else 0.0
        support_basis = "actions_observed"

    out = {
        "n": int(n),
        "ess": ess,
        "ess_ratio": ess / n if n else 0.0,
        "predicted_relative_se": predicted_relative_se(ess, reward),
        "predicted_relative_se_ipw": predicted_relative_se_ipw(ess, n, reward),
        "no_reward_logged": bool(reward is not None and np.size(reward) > 0 and not np.any(reward)),
        "mean_weight": mean_w,
        "mean_weight_se": se_mean_w,
        "max_weight": float(w.max()) if n else 0.0,
        "weight_quantiles": {q: float(np.quantile(w, p)) for q, p in
                             (("p50", 0.5), ("p90", 0.9), ("p99", 0.99))},
        "top_1pct_weight_share": tail_share,
        "clip": clip,
        "clipped_share": clipped_share,
        "zero_weight_share": float(np.mean(w == 0)),
        "pscore_min": float(pscore.min()),
        "pscore_median": float(np.median(pscore)),
        "pscore_below_1pct_share": float(np.mean(pscore < 0.01)),
        "unsupported_mass": unsupported,
        "support_basis": support_basis,
        "histogram": weight_histogram(w),
    }
    out["flag"] = reliability_flag(out)
    return out


def reliability_flag(d: dict) -> dict:
    """Green / amber / red verdict on whether weighting-based estimates can be trusted."""
    level = "reliable"
    reasons: List[str] = []

    def raise_to(new_level: str, reason: str):
        nonlocal level
        if _ORDER[new_level] > _ORDER[level]:
            level = new_level
        reasons.append(reason)

    ratio, ess = d["ess_ratio"], d["ess"]
    size = f"Effective sample size is {ess:,.0f} of {d['n']:,} rounds ({ratio:.1%})"
    rse = d.get("predicted_relative_se")
    rse_ipw = d.get("predicted_relative_se_ipw")
    if rse is not None and rse_ipw is None and ess > 0 and d["n"] > 0:
        # Diagnostics saved before IPW's own number was stored: it follows from what they do hold.
        rse_ipw = float(np.sqrt(rse ** 2 + max(1.0 / ess - 1.0 / d["n"], 0.0)))
    if not np.isfinite(ess) or (rse is not None and not np.isfinite(rse)):
        # A comparison with something that is not a number is false, which would read as "reliable".
        raise_to("unreliable", "The weights cannot be summarised: at least one is not a finite number.")
        return {"level": level, "label": FLAG_LABELS[level], "reasons": reasons}
    if d.get("no_reward_logged"):
        # One reward in the whole log already reads unreliable; none at all says less, not more.
        raise_to("unreliable", f"{size}, but no logged round has a reward: the value cannot be told apart from zero.")
    elif rse is not None:
        # How finely these rounds can pin the value down, given how much the reward varies.
        both = (f"{size}. With this spread of rewards, one standard error of SNIPW and DR is about {rse:.1%} of the "
                f"value")
        if rse > RELATIVE_SE_UNRELIABLE:
            raise_to("unreliable", f"{both}: a miss of more than 5% is likely.")
        elif rse_ipw is not None and rse_ipw > RELATIVE_SE_IPW_CAUTION:
            raise_to("caution", f"{both}, and of IPW is about {rse_ipw:.1%}: a miss of more than 5% would not be "
                                "surprising for IPW.")
    elif ess < ESS_UNRELIABLE:
        raise_to("unreliable", f"{size}.")
    elif ess < ESS_CAUTION:
        raise_to("caution", f"{size}.")
    if ess < ESS_ABSOLUTE_UNRELIABLE and level != "unreliable":
        # Rewards that hardly vary keep the score low however few rounds carry the weight.
        raise_to("unreliable", f"{size}: fewer than {ESS_ABSOLUTE_UNRELIABLE:.0f} effective rounds is too few to "
                               "rely on, however little the reward varies.")

    # Under the automatic cap the clipped-weight share is reported but does not move the flag, and neither
    # does the share of weight carried by the heaviest 1% of rounds. See the note on the thresholds above.
    clipped = d["clipped_share"]
    cap = d.get("clip")
    if cap is not None and d["n"] > 0 and cap < np.sqrt(d["n"]) * (1.0 - 1e-9):
        cut = (f"{clipped:.1%} of weights are above the cap of {cap:g}, which is tighter than the automatic one "
               f"({np.sqrt(d['n']):.0f}): IPW and DR are pulled towards zero by what it cuts off.")
        if clipped > TIGHT_CAP_CLIPPED_UNRELIABLE:
            raise_to("unreliable", cut)
        elif clipped > TIGHT_CAP_CLIPPED_CAUTION:
            raise_to("caution", cut)

    # Under correct propensities and full support the mean weight is 1. Only flag a
    # gap that is both large and well outside sampling noise.
    gap = abs(d["mean_weight"] - 1.0)
    noise = 3.0 * d["mean_weight_se"]
    if gap > max(MEAN_WEIGHT_UNRELIABLE, noise):
        raise_to("unreliable", f"Mean weight is {d['mean_weight']:.2f}; it should be close to 1.")
    elif gap > max(MEAN_WEIGHT_CAUTION, noise):
        raise_to("caution", f"Mean weight is {d['mean_weight']:.2f}; it should be close to 1.")

    unsupported = d.get("unsupported_mass")
    if unsupported is not None:
        what = ("on actions the logging policy takes less than 0.1% of the time"
                if d.get("support_basis") == "logging_distribution"
                else "on actions that never appear in the log")
        if unsupported > UNSUPPORTED_UNRELIABLE:
            raise_to("unreliable", f"{unsupported:.1%} of the new policy's choices fall {what}.")
        elif unsupported > UNSUPPORTED_CAUTION:
            raise_to("caution", f"{unsupported:.1%} of the new policy's choices fall {what}.")

    if not reasons:
        clipping = ("no weight is clipped" if clipped == 0
                    else "fewer than 0.01% of weights are clipped" if clipped < 0.00005
                    else f"{clipped:.2%} of weights are clipped")
        precise = ""
        if rse is not None:
            precise = f"; one standard error of SNIPW and DR is about {rse:.1%} of the value"
            if rse_ipw is not None:
                precise += f", and of IPW is about {rse_ipw:.1%}"
        reasons.append(f"{size} and {clipping}{precise}.")
    return {"level": level, "label": FLAG_LABELS[level], "reasons": reasons}


def propensity_sanity(pscore: np.ndarray) -> List[str]:
    """Hard problems with recorded propensities. An empty list means they are usable."""
    problems = []
    if not np.all(np.isfinite(pscore)):
        problems.append("Some propensities are missing or not numbers.")
    if np.any(pscore <= 0):
        problems.append("Some propensities are zero or negative.")
    if np.any(pscore > 1 + 1e-9):
        problems.append("Some propensities are greater than 1.")
    return problems
