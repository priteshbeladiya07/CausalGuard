"""The project's own words, taken from the Round 1 abstract.

Templates render from these structures, so the site and the abstract cannot
drift apart: change the text here and every page that quotes it follows.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import List, Optional

from markupsafe import Markup

PROJECT = {
    "name": "CausalGuard",
    "descriptor": "Off-policy evaluation and counterfactual verification engine",
    "event": "Perceptron Hackathon 2026",
    "host": "IITB-Optiver AI Innovation Lab",
    "stage": "Round 1 abstract",
    "problem": "Problem 3",
    "problem_title": "Did the policy actually work, or did it just look like it did?",
    "theme": "Theme 2",
    "theme_title": "Cause and effect in AI decisions",
    "theme_inline": "cause and effect in AI decisions",
    "focus": ["Off-policy evaluation", "Counterfactual verification", "Causal impact"],
}

TEAM = [
    {"name": "Pritesh Beladiya", "initials": "PB",
     "workstream": "Synthetic world, drift, refit and exact true values",
     "tools": [("Simulation lab", "pages.lab")]},
    {"name": "Jeet Gondaliya", "initials": "JG",
     "workstream": "Open Bandit loading, overlap diagnostics and estimators",
     "tools": [("Real logs", "pages.real_logs")]},
    {"name": "Atharva Sharma", "initials": "AS",
     "workstream": "Bootstrap intervals, scoring, demo notebook and the Γ analysis",
     "tools": [("Benchmark", "pages.benchmark"), ("Γ sensitivity", "pages.sensitivity")]},
]

# Dates are from the abstract's milestone list; the year is the hackathon's.
MILESTONES = [
    {"end": date(2026, 11, 10), "when": "By 10 Nov", "what": "Design fixed"},
    {"start": date(2026, 11, 11), "end": date(2026, 11, 23), "when": "11 to 23 Nov",
     "what": "Synthetic pipeline with naive, IPW and DR, plus Open Bandit loading"},
    {"end": date(2026, 12, 1), "when": "By 1 Dec", "what": "MVP demo with bootstrap intervals",
     "note": "Midway report"},
    {"start": date(2026, 12, 2), "end": date(2026, 12, 10), "when": "2 to 10 Dec",
     "what": "Feedback-loop and confounding experiments"},
    {"start": date(2026, 12, 11), "end": date(2026, 12, 14), "when": "11 to 14 Dec",
     "what": "Demo and rehearsal"},
]

PILOT = {"seeds": 20, "rounds": 5000, "true_value": 0.710, "naive_off_by": 0.126, "dr_off_by": 0.010}

# The same three quantities from this site's own simulator: the lab's default scenario (one change,
# drift 0.6), 200 seeds of 5,000 rounds (results/validation.json, "naive_vs_dr"). They differ from
# the pilot by the drift setting and the draw of seeds: the naive error is set by the drift, and at
# 0.76 it is the pilot's (results/pilot_consistency_lab.json). It is not library versions (the lab
# gives the same numbers on Python 3.13 / NumPy 2.5 and on Python 3.9 / the obp 0.5.5 stack).
# tests/test_results_consistency.py checks these against the two result files.
LAB = {"seeds": 200, "rounds": 5000, "true_value": 0.702, "naive_off_by": 0.105, "dr_off_by": 0.009,
       "default_drift": 0.6, "pilot_drift": 0.76, "naive_off_by_at_pilot_drift": 0.127}

EFFECTS = [
    {"name": "Selection",
     "text": "The old policy chose actions based on context, so actions and rewards are correlated for "
             "reasons unrelated to the new policy."},
    {"name": "Drift",
     "text": "Users and contexts change between the two periods, so the gap mixes policy effect with "
             "population change."},
    {"name": "Feedback",
     "text": "A policy refit on its own logs explores less, so later logs cover less of the action space."},
]

WORLDS = [
    {"name": "Closed-loop synthetic world", "tag": "Truth known",
     "text": "The Open Bandit Pipeline's synthetic generator, extended with context drift and a deployed "
             "policy that is periodically refit on its own logs. Both policies' true values are computed "
             "on the same contexts, so the true counterfactual is exact.",
     "endpoint": "pages.lab", "action": "Open the simulation lab"},
    {"name": "Real logs", "tag": "Cross-check, not truth",
     "text": "ZOZO's Open Bandit Dataset. Log from the bts policy, estimate the random policy's value "
             "from the recorded propensity scores, and compare with random's observed click rate, and "
             "the reverse, per campaign.",
     "endpoint": "pages.real_logs", "action": "Evaluate real logs"},
]

ESTIMATOR_FAMILIES = [
    {"family": "Baselines", "members": [
        {"name": "Naive before/after", "formula": "mean reward after − mean reward before",
         "text": "What a dashboard reports. Wrong whenever selection, drift or feedback is present."},
        {"name": "Direct method", "formula": Markup("mean of Σ<sub>a</sub> π<sub>e</sub>(a | x) · q̂(x, a)"),
         "text": "A scikit-learn logistic reward model, averaged under the new policy. Only as good as "
                 "the model."}]},
    {"family": "Weighting", "members": [
        {"name": "IPW", "formula": Markup("mean of w · r, where w = π<sub>e</sub>(a | x) / p(a | x)"),
         "text": "Reweights logged rewards by propensity. Unbiased, at the cost of variance."},
        {"name": "Self-normalized IPW", "formula": "Σ w · r / Σ w",
         "text": "Divides by the sum of weights. A little bias for much less variance under weak overlap."}]},
    {"family": "Robust estimators", "members": [
        {"name": "Doubly robust", "formula": "direct method + mean of w · (r − q̂(x, a))",
         "text": "Right if either the reward model or the propensities are right."},
        {"name": "DR with shrinkage", "formula": "DR, with w replaced by λw / (w² + λ)",
         "text": "Shrinks the largest weights so a handful of rounds cannot dominate."}]},
]

MVP = [
    {"title": "Standard OPE method",
     "text": "IPW and DR on the synthetic world and on one Open Bandit campaign (All), reported as "
             "estimate versus ground truth."},
    {"title": "Naive versus estimate",
     "text": "A scenario where a deployed policy appears to improve average reward only because the "
             "context mix shifted, while DR matches the known counterfactual."},
]

STRETCH = [
    {"title": "Uncertainty",
     "text": "Every estimate carries a bootstrap interval, so the demo shows a range, not a point. This "
             "is the natural next step because the MVP estimators already exist.",
     "endpoint": "pages.lab"},
    {"title": "Unobserved confounding",
     "text": "In the synthetic world the old policy acts on a hidden feature that also drives reward, "
             "and the estimator receives only the propensity given the observed features. Each "
             "propensity is scaled by up to a factor Γ, a marginal-sensitivity-style bound, and the "
             "analysis reports the Γ at which the apparent improvement could disappear.",
     "endpoint": "pages.sensitivity"},
]

NOVELTY = [
    {"title": "Feedback-loop benchmark",
     "text": "Each estimator's error measured over successive deployment rounds as the policy refits "
             "and contexts drift, instead of on a single static log.",
     "endpoint": "pages.benchmark", "action": "Run the benchmark"},
    {"title": "Reliability flag",
     "text": "Effective sample size and share of clipped weights reported beside each estimate, with a "
             "test of whether the flag predicts when the estimate fails.",
     "endpoint": "pages.lab", "action": "See it beside an estimate"},
    {"title": "Planted-confounder test with a known answer",
     "text": "A hidden feature is planted in the simulator, so the Γ bound can be checked against the "
             "truth.",
     "endpoint": "pages.sensitivity", "action": "Run the Γ analysis"},
]

EVALUATION = [
    {"term": "Datasets and simulators",
     "text": "The closed-loop synthetic world, scored against the exact counterfactual value, and the "
             "Open Bandit Dataset, scored against the other policy's observed click rate."},
    {"term": "Baselines",
     "text": "Naive before/after, the direct method and plain IPW, compared against SNIPW, DR and DR "
             "with shrinkage."},
    {"term": "Metrics",
     "text": "Relative error and RMSE over 20 or more seeds; 95% interval coverage and width; Spearman "
             "rank correlation across candidate policies (does the estimator pick the right winner?); "
             "error growth across deployment rounds."},
    {"term": "Claim tested",
     "text": "The naive number misleads in the closed loop, DR and SNIPW stay near the truth, and the "
             "reliability flag predicts failures."},
]

RISKS = [
    {"risk": "The Open Bandit download or the latest obp may not install on newer Python.",
     "answer": "Pin a working version (Python 3.9 or 3.10). The synthetic world alone meets the MVP."},
    {"risk": "Weak overlap makes IPW noisy.",
     "answer": "Use self-normalisation, clipping and DR."},
    {"risk": "The sensitivity analysis may not finish.",
     "answer": "It is a stretch goal and does not block the MVP."},
]

# The architecture diagram, stage by stage, and where each stage lives on this site.
PIPELINE = [
    {"id": "1A", "title": "Closed-loop synthetic world", "kind": "source", "badge": "Exact counterfactual",
     "lines": ["Simulator supplies contexts and rewards", "Deployed policy logs action and propensity",
               "Context drift; policy refit each round"],
     "foot": "Loop: log, evaluate, refit, next round", "endpoint": "pages.lab"},
    {"id": "1B", "title": "Open Bandit Dataset (ZOZO)", "kind": "source", "badge": "Real logs, per campaign",
     "lines": ["bts and random policy logs", "Context, action, reward, recorded propensity",
               "Compare estimates with the other policy's observed click rate"],
     "foot": "A cross-check, not truth", "endpoint": "pages.real_logs"},
    {"id": "", "title": "Shared logged-data contract", "kind": "contract",
     "lines": ["Validate and align context x, action a, reward r and propensity p(a | x) by campaign or round"]},
    {"id": "2", "title": "Data quality and overlap gate", "kind": "pipeline",
     "parts": [("Propensity sanity", "Action-support check"),
               ("Effective sample size", "Weight distribution and tails"),
               ("Clipped-weight share", "Surface poor-overlap risk")],
     "summary": "Propensity sanity, effective sample size and the share of clipped weights.",
     "foot": "Diagnostics inform reliability; they do not guarantee validity."},
    {"id": "3", "title": "Off-policy estimation engine", "kind": "pipeline",
     "parts": [("Baselines", "Naive before/after; direct method (logistic)"),
               ("Weighting", "IPW; self-normalized IPW"),
               ("Robust estimators", "Doubly robust; DR with shrinkage")],
     "summary": "Baselines, weighting and robust estimators, all on the same logs."},
    {"id": "4", "title": "Uncertainty estimation", "kind": "pipeline",
     "lines": ["Bootstrap intervals; report a 95% range, not only a point estimate"],
     "summary": "Bootstrap intervals, so every estimate is a range and not only a point."},
    {"id": "5", "title": "Evaluation and reliability", "kind": "evaluation",
     "parts": [("Synthetic track", "Estimate versus exact counterfactual: relative error, RMSE, "
                                   "interval coverage and width, rank and drift"),
               ("Real-log track", "Cross-policy click-rate check per campaign; inspect support and "
                                  "estimate stability")],
     "summary": "Scored against the exact counterfactual, or cross-checked against an observed click rate.",
     "endpoint": "pages.benchmark"},
    {"id": "6", "title": "Reproducible demo", "kind": "evaluation",
     "lines": ["Fresh-seed run: naive versus estimated versus true or observed",
               "Bootstrap bands, reliability flag, per-round plots"],
     "summary": "Runs that repeat on a fresh seed, with bootstrap bands, the flag and per-round plots.",
     "endpoint": "pages.runs"},
]

PIPELINE_STRETCH = {
    "title": "Γ sensitivity", "tag": "Stretch goal",
    "lines": ["A hidden feature drives action and reward",
              "Scale propensity within Γ and find when the apparent lift could disappear"],
    "endpoint": "pages.sensitivity",
}

CONTACT_TOPICS = [
    ("question", "A question about the method"),
    ("reproduce", "Reproducing a result"),
    ("data", "Using my own logged data"),
    ("collaborate", "Working with the team"),
    ("other", "Something else"),
]


def milestones(today: Optional[date] = None) -> List[dict]:
    """Milestones with a status for today: done, current or upcoming."""
    today = today or date.today()
    out, previous_end = [], None
    for item in MILESTONES:
        start = item.get("start") or (previous_end + timedelta(days=1) if previous_end else None)
        end = item["end"]
        if today > end:
            status = "done"
        elif start is None or today >= start:
            status = "current"
        else:
            status = "upcoming"
        out.append({**item, "status": status, "start": start,
                    "status_label": {"done": "Done", "current": "In progress", "upcoming": "Upcoming"}[status],
                    "days_left": (end - today).days if status == "current" else None})
        previous_end = end
    # Only the earliest unfinished milestone is "in progress"; later open-ended ones wait their turn.
    seen_current = False
    for item in out:
        if item["status"] == "current":
            if seen_current:
                item["status"], item["status_label"], item["days_left"] = "upcoming", "Upcoming", None
            seen_current = True
    return out
