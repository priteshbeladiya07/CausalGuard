"""Parameter definitions for every tool.

One source of truth: the forms are rendered from these definitions, the API
validates against them, and the presets are checked against them at import.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

MAX_SEED = 2_147_483_647


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str                      # "int" | "float" | "choice"
    default: Any
    group: str
    help: str = ""
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[Tuple[Tuple[str, str], ...]] = None
    show_if: Optional[Tuple[str, Tuple[str, ...]]] = None   # (other key, values that reveal this field)

    def to_dict(self) -> dict:
        return {
            "key": self.key, "label": self.label, "kind": self.kind, "default": self.default,
            "group": self.group, "help": self.help, "min": self.min, "max": self.max, "step": self.step,
            "choices": [list(c) for c in self.choices] if self.choices else None,
            "show_if": {"key": self.show_if[0], "values": list(self.show_if[1])} if self.show_if else None,
        }


# ---------------------------------------------------------------------------- shared fields
def _world(group="World") -> List[Param]:
    return [
        Param("n_rounds", "Logged rounds per period", "int", 5000, group, min=500, max=50000, step=500,
              help="How many decisions the deployed policy logs in each period."),
        Param("n_actions", "Actions", "int", 6, group, min=2, max=20, step=1,
              help="How many options the policy chooses between."),
        Param("dim_context", "Context features", "int", 5, group, min=2, max=20, step=1,
              help="Observed features describing each round."),
        Param("nonlinearity", "Reward-model misspecification", "float", 0.8, group, min=0, max=3, step=0.1,
              help="Strength of a reward pattern the logistic model cannot fit. 0 means the model is "
                   "correctly specified."),
    ]


def _old_policy(group="Old policy") -> List[Param]:
    return [
        Param("old_beta", "Greediness", "float", 2.0, group, min=0, max=10, step=0.25,
              help="0 chooses uniformly at random. Higher values concentrate on the top-scoring action."),
        Param("old_noise", "Model error", "float", 0.6, group, min=0, max=3, step=0.1,
              help="0 knows the true action effects. 1 has as much error as signal."),
        Param("epsilon", "Exploration floor", "float", 0.02, group, min=0, max=0.5, step=0.005,
              help="Share of rounds chosen uniformly at random, which keeps propensities away from zero."),
    ]


def _estimation(group="Estimation", bootstrap_default=1000, bootstrap_max=2000) -> List[Param]:
    return [
        Param("clip", "Weight clipping threshold", "float", 0.0, group, min=0, max=1000, step=1,
              help="IPW and DR cap importance weights here. Leave it at 0 to use the square root of the "
                   "number of logged rounds (71 for 5,000 rounds): the cap then grows with the log, so "
                   "the bias it causes shrinks. The share of capped weights is shown beside the reliability flag."),
        Param("n_folds", "Cross-fitting folds", "int", 3, group, min=1, max=5, step=1,
              help="The reward model predicts each round from a fit that never saw it. 1 turns this off."),
        Param("n_bootstrap", "Bootstrap resamples", "int", bootstrap_default, group, min=100, max=bootstrap_max,
              step=100, help="Resamples of the logged rounds used for every interval."),
        Param("ci_level", "Interval level", "choice", "0.95", group,
              choices=(("0.90", "90%"), ("0.95", "95%"), ("0.99", "99%"))),
    ]


def _stress(group="Stress test") -> List[Param]:
    return [
        Param("pscore_noise", "Propensity noise", "float", 0.0, group, min=0, max=1, step=0.05,
              help="Each recorded propensity is multiplied by log-normal noise of this size (0.25 is "
                   "roughly 25%) and capped at 1. 0 records the true propensities."),
        Param("reward_model", "Reward model", "choice", "fitted", group,
              choices=(("fitted", "Fitted logistic model"), ("constant", "Deliberately wrong: one constant")),
              help="The constant model predicts the logged average for every context and action: no shape, "
                   "but the right level, which is the mildest way for a reward model to be wrong."),
    ]


_SEED = Param("seed", "Seed", "int", 2026, "Scenario", min=0, max=MAX_SEED, step=1,
              help="Same seed, same world and same numbers.")

# ---------------------------------------------------------------------------- simulation lab
SIMULATION_PARAMS: List[Param] = [
    Param("mode", "Type", "choice", "before_after", "Scenario",
          choices=(("before_after", "One change, before and after"),
                   ("closed_loop", "Closed loop with refits")),
          help="One change compares an old and a new policy. The closed loop refits the deployed "
               "policy on its own logs every round."),
    _SEED,
    *_world(),
    Param("drift", "Context drift per period", "float", 0.6, "World", min=-2, max=2, step=0.05,
          help="How far the context mix moves each period, in standard deviations. Positive drift "
               "raises reward for every action."),
    *_old_policy(),
    Param("new_kind", "New policy", "choice", "model", "New policy",
          choices=(("model", "A different model"),
                   ("refit", "The deployed policy refit on its own logs"),
                   ("uniform", "Uniform random")),
          help="The policy whose value is in question."),
    Param("new_beta", "Greediness", "float", 2.0, "New policy", min=-5, max=10, step=0.25,
          show_if=("new_kind", ("model", "refit")),
          help="Negative values prefer the worst-scoring action. In the closed loop a refit follows "
               "the loop's own schedule instead."),
    Param("new_noise", "Model error", "float", 0.6, "New policy", min=0, max=3, step=0.1,
          show_if=("new_kind", ("model",)),
          help="0 knows the true action effects. 1 has as much error as signal."),
    Param("n_deployments", "Deployment rounds", "int", 5, "Closed loop", min=2, max=8, step=1,
          show_if=("mode", ("closed_loop",)),
          help="Each round logs, evaluates the new policy, then refits the deployed one."),
    Param("refit_greediness", "Greediness added per refit", "float", 0.5, "Closed loop", min=0, max=2, step=0.1,
          show_if=("mode", ("closed_loop",)),
          help="Each refit multiplies the starting greediness by one more of this amount, so later "
               "policies explore less."),
    Param("refit_memory", "Refit on", "choice", "all", "Closed loop",
          choices=(("all", "All logs so far"), ("last", "Only the latest round")),
          show_if=("mode", ("closed_loop",))),
    *_estimation(),
    *_stress(),
]

SIMULATION_PRESETS = [
    {"id": "drift-trap", "name": "Drift makes it look like a win",
     "description": "The new policy is a different model of similar quality. The context mix moves "
                    "towards easier rounds, so average reward rises whether or not the change helped.",
     "values": {"mode": "before_after", "drift": 0.6, "new_kind": "model", "new_beta": 2.0, "new_noise": 0.6}},
    {"id": "real-win", "name": "A real improvement",
     "description": "A better model, no drift. Before/after and the counterfactual should agree.",
     "values": {"mode": "before_after", "drift": 0.0, "new_kind": "model", "new_beta": 3.0, "new_noise": 0.2}},
    {"id": "hidden-win", "name": "A real improvement hidden by drift",
     "description": "The new policy is better, but the context mix moves towards harder rounds and "
                    "before/after reports a loss.",
     "values": {"mode": "before_after", "drift": -0.6, "new_kind": "model", "new_beta": 3.0, "new_noise": 0.2}},
    {"id": "poor-overlap", "name": "Poor overlap",
     "description": "A greedy old policy and a new policy that prefers different actions. The "
                    "reliability flag should fire.",
     "values": {"mode": "before_after", "drift": 0.0, "old_beta": 5.0, "epsilon": 0.005,
                "new_kind": "model", "new_beta": 5.0, "new_noise": 1.5}},
    {"id": "closed-loop", "name": "Closed loop with five refits",
     "description": "The deployed policy is refit on its own logs each round while contexts drift.",
     "values": {"mode": "closed_loop", "drift": 0.15, "n_deployments": 5, "refit_greediness": 0.5}},
]

# ---------------------------------------------------------------------------- benchmark
BENCHMARK_PARAMS: List[Param] = [
    Param("n_seeds", "Seeds", "int", 20, "Benchmark", min=5, max=200, step=1,
          help="Independent worlds. The abstract's evaluation plan asks for 20 or more; the reported "
               "numbers use 200 (scripts/run_validation.py)."),
    Param("seed", "First seed", "int", 2026, "Benchmark", min=0, max=MAX_SEED, step=1,
          help="Seeds run from this value upwards."),
    Param("n_deployments", "Deployment rounds", "int", 5, "Benchmark", min=1, max=8, step=1,
          help="1 scores a single static log. More rounds measure error growth as the policy refits."),
    Param("refit_greediness", "Greediness added per refit", "float", 0.5, "Benchmark", min=0, max=2, step=0.1),
    Param("failure_threshold", "Failure threshold", "float", 0.05, "Benchmark", min=0.01, max=0.5, step=0.01,
          help="An estimate fails when its relative error exceeds this. Used to test the reliability flag."),
    *_world(),
    Param("drift", "Context drift per period", "float", 0.15, "World", min=-2, max=2, step=0.05,
          help="How far the context mix moves each period, in standard deviations."),
    *_old_policy(),
    Param("new_kind", "New policy", "choice", "model", "New policy",
          choices=(("model", "A different model"),
                   ("refit", "The deployed policy refit on its own logs"),
                   ("uniform", "Uniform random")),
          help="The policy every round tries to value."),
    Param("new_beta", "Greediness", "float", 2.0, "New policy", min=-5, max=10, step=0.25,
          show_if=("new_kind", ("model", "refit"))),
    Param("new_noise", "Model error", "float", 0.6, "New policy", min=0, max=3, step=0.1,
          show_if=("new_kind", ("model",))),
    *_estimation(bootstrap_default=1000, bootstrap_max=1000),
]

BENCHMARK_PRESETS = [
    {"id": "evaluation-plan", "name": "Evaluation plan from the abstract",
     "description": "20 seeds, five deployment rounds with drift and refit, 5,000 logged rounds each.",
     "values": {}},
    {"id": "validation", "name": "Validation run: 100 seeds",
     "description": "The evaluation plan with enough seeds for the intervals on coverage and failure rates "
                    "to be narrow. Takes a few minutes.",
     "values": {"n_seeds": 100}},
    {"id": "static-log", "name": "Single static log",
     "description": "The standard recipe: one log, no refit. A baseline for the feedback-loop numbers.",
     "values": {"n_deployments": 1}},
    {"id": "aggressive-refit", "name": "Aggressive refits",
     "description": "Each refit gets much greedier, so overlap collapses faster.",
     "values": {"n_deployments": 6, "refit_greediness": 1.2, "epsilon": 0.01}},
]

# ---------------------------------------------------------------------------- sensitivity
SENSITIVITY_PARAMS: List[Param] = [
    _SEED,
    Param("hidden_reward", "Hidden feature's effect on reward", "float", 1.0, "Planted confounder",
          min=0, max=3, step=0.1,
          help="How strongly an unobserved coin flip changes which actions pay off."),
    Param("hidden_policy", "Hidden feature's effect on the old policy", "float", 0.5, "Planted confounder",
          min=0, max=2, step=0.05,
          help="How hard the same coin flip pushes the old policy towards the actions it favours. "
               "This sets how far the true propensities sit from the recorded ones."),
    Param("gamma_max", "Largest Γ to scan", "float", 3.0, "Planted confounder", min=1.5, max=10, step=0.5,
          help="The sensitivity curve is drawn from Γ = 1 up to this value."),
    *_world(),
    *_old_policy(),
    Param("new_beta", "Greediness", "float", 4.0, "New policy", min=-5, max=10, step=0.25,
          help="Higher values concentrate on the top-scoring action."),
    Param("new_noise", "Model error", "float", 0.2, "New policy", min=0, max=3, step=0.1,
          help="0 knows the true action effects. 1 has as much error as signal."),
    Param("n_bootstrap", "Bootstrap resamples", "int", 300, "Estimation", min=100, max=1000, step=100,
          help="Used for the interval around each sensitivity bound."),
    Param("ci_level", "Interval level", "choice", "0.95", "Estimation",
          choices=(("0.90", "90%"), ("0.95", "95%"), ("0.99", "99%"))),
]

SENSITIVITY_PRESETS = [
    {"id": "planted", "name": "Planted confounder",
     "description": "The old policy acts on a hidden feature that also drives reward.",
     "values": {}},
    {"id": "no-confounding", "name": "No hidden confounding",
     "description": "A control: with nothing hidden, the estimate should already match the truth at Γ = 1.",
     "values": {"hidden_reward": 0.0, "hidden_policy": 0.0}},
    {"id": "strong", "name": "Strong confounder",
     "description": "A hidden feature with a large effect on both choice and reward.",
     "values": {"hidden_reward": 2.0, "hidden_policy": 1.0, "gamma_max": 6.0}},
]

# ---------------------------------------------------------------------------- real logs
REAL_LOG_PARAMS: List[Param] = [
    Param("target_policy", "Policy to evaluate", "choice", "uniform", "Policies",
          choices=(("uniform", "Uniform random over items"),
                   ("reference", "The reference log's policy")),
          help="Uniform is exact for Open Bandit's random policy. The reference option estimates a "
               "policy from how often it showed each item at each position."),
    Param("n_items", "Number of items", "int", 0, "Policies", min=0, max=2000, step=1,
          help="Leave at 0 to count the items that appear in the logs. Set it when the catalogue has "
               "items that a small sample never shows."),
    Param("seed", "Seed", "int", 2026, "Estimation", min=0, max=MAX_SEED, step=1,
          help="Fixes the cross-fitting folds and the bootstrap resamples."),
    Param("model_kind", "Reward model", "choice", "auto", "Estimation",
          choices=(("auto", "Choose for me"), ("additive", "Additive (many items)"),
                   ("per_action", "One model per item")),
          help="Additive shares one context effect across items, which suits logs with few clicks per item."),
    *_estimation(),
]

PARAM_SETS: Dict[str, List[Param]] = {
    "simulation": SIMULATION_PARAMS,
    "benchmark": BENCHMARK_PARAMS,
    "sensitivity": SENSITIVITY_PARAMS,
    "real_log": REAL_LOG_PARAMS,
}

PRESETS: Dict[str, list] = {
    "simulation": SIMULATION_PRESETS,
    "benchmark": BENCHMARK_PRESETS,
    "sensitivity": SENSITIVITY_PRESETS,
    "real_log": [],
}

# Largest job a single request may queue: seeds x periods x rounds.
MAX_BENCHMARK_WORK = 6_000_000


def defaults(kind: str) -> Dict[str, Any]:
    return {p.key: p.default for p in PARAM_SETS[kind]}


def groups(kind: str) -> List[dict]:
    """Parameters grouped in display order."""
    out: List[dict] = []
    index: Dict[str, dict] = {}
    for p in PARAM_SETS[kind]:
        if p.group not in index:
            index[p.group] = {"name": p.group, "params": []}
            out.append(index[p.group])
        index[p.group]["params"].append(p)
    return out


def _number_text(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:g}"


def validate(kind: str, raw: Optional[dict]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Coerce and check a submitted configuration.

    Returns ``(clean, errors)``. Missing keys take their defaults; unknown keys are ignored.
    """
    raw = raw if isinstance(raw, dict) else {}
    clean: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    for p in PARAM_SETS[kind]:
        value = raw.get(p.key, p.default)
        if value is None or value == "":
            value = p.default
        if p.kind == "choice":
            value = str(value)
            allowed = [c[0] for c in p.choices]
            if value not in allowed:
                errors[p.key] = f"{p.label}: choose one of the listed options."
                continue
            clean[p.key] = value
            continue
        if isinstance(value, bool):
            errors[p.key] = f"{p.label} must be a number."
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors[p.key] = f"{p.label} must be a number."
            continue
        if number != number or number in (float("inf"), float("-inf")):
            errors[p.key] = f"{p.label} must be a number."
            continue
        if p.kind == "int":
            if not number.is_integer():
                errors[p.key] = f"{p.label} must be a whole number."
                continue
            number = int(number)
        if (p.min is not None and number < p.min) or (p.max is not None and number > p.max):
            errors[p.key] = f"{p.label} must be between {_number_text(p.min)} and {_number_text(p.max)}."
            continue
        clean[p.key] = number
    if errors:
        return clean, errors

    if 0 < clean.get("clip", 0) < 1:
        errors["clip"] = "Weight clipping threshold must be 0 (automatic) or at least 1."
    if kind == "benchmark":
        work = clean["n_seeds"] * (clean["n_deployments"] + 1) * clean["n_rounds"]
        if work > MAX_BENCHMARK_WORK:
            errors["n_seeds"] = ("This benchmark is too large to queue. Reduce the seeds, the deployment "
                                 "rounds or the logged rounds per period.")
    if kind in ("simulation", "benchmark", "sensitivity", "real_log") and "ci_level" in clean:
        clean["ci_level"] = float(clean["ci_level"])
    return clean, errors


def _check_presets() -> None:
    for kind, presets in PRESETS.items():
        for preset in presets:
            _, errors = validate(kind, {**defaults(kind), **preset["values"]})
            if errors:  # pragma: no cover - a programming error caught at import
                raise ValueError(f"Preset {preset['id']} is invalid: {errors}")


_check_presets()
