"""The simulation lab: one change or a closed loop, scored against exact truth.

Each deployment round does what the architecture diagram's loop says:

    log -> evaluate -> refit -> next round

* The deployed policy logs ``n`` rounds on that period's contexts.
* The new policy is evaluated on those logs with every estimator.
* The exact counterfactual value of the new policy on the *same contexts* is
  computed from the known reward function.
* The new policy is also run on the following period's (drifted) contexts. Its
  realised average reward there is the "after" number that a naive before/after
  comparison would have reported.
* In the closed loop, the deployed policy is then refit on its own logs, gets
  greedier, and logs the next round. Later logs cover less of the action space.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
from scipy.stats import spearmanr

from .bootstrap import bootstrap_means, percentile_interval
from .estimators import ESTIMATOR_INFO
from .pipeline import LoggedData, OPE_KEYS, estimate_points, evaluate_target, fit_reward_model
from .policies import Policy, SoftmaxLinearPolicy, UniformPolicy, model_policy, oracle_family
from .reward_model import PerActionModel
from .world import World, WorldSpec

ProgressFn = Callable[[str, float, str], None]

STAGES = [
    ("world", "Simulate the world and log rounds"),
    ("gate", "Data quality and overlap gate"),
    ("estimate", "Off-policy estimators"),
    ("bootstrap", "Bootstrap intervals"),
    ("evaluate", "Score against the exact counterfactual"),
]

RANKING_BETAS = (-3.0, -1.0, 0.0, 1.0, 3.0, 6.0)


def _noop(stage: str, fraction: float, message: str = "") -> None:
    return None


def stream(seed: int, *tags: int) -> np.random.Generator:
    """An independent, reproducible random stream for one purpose."""
    return np.random.default_rng([int(seed), *[int(t) for t in tags]])


@dataclass
class Deployment:
    """One period of a policy running in the world."""

    period: int
    x: np.ndarray
    u: np.ndarray
    probs: np.ndarray             # what the policy actually did (may depend on the hidden feature)
    observable_probs: np.ndarray  # P(a | x): all an analyst can know
    action: np.ndarray
    reward: np.ndarray
    q: np.ndarray                 # true expected reward of every action for these units
    context_shift: float
    policy_label: str = "Deployed policy"

    @property
    def n(self) -> int:
        return len(self.reward)

    @property
    def mean_reward(self) -> float:
        return float(self.reward.mean())

    def value_of(self, probs: np.ndarray) -> float:
        """Exact value of any policy on this period's contexts."""
        return float(np.mean(np.sum(probs * self.q, axis=1)))

    def logged(self) -> LoggedData:
        rows = np.arange(self.n)
        return LoggedData(context=self.x, action=self.action, reward=self.reward,
                          pscore=self.observable_probs[rows, self.action], n_actions=self.probs.shape[1])


def deploy(world: World, policy: Policy, *, period: int, n: int, drift: float,
           rng: np.random.Generator) -> Deployment:
    x, u = world.sample_contexts(n, period, drift, rng)
    probs = policy.probs(x, u)
    cumulative = np.cumsum(probs, axis=1)
    action = np.minimum((rng.random(n)[:, None] > cumulative).sum(axis=1), probs.shape[1] - 1)
    q = world.expected_reward(x, u)
    reward = (rng.random(n) < q[np.arange(n), action]).astype(float)
    observable = policy.observable_probs(x) if policy.uses_hidden else probs
    return Deployment(period=period, x=x, u=u, probs=probs, observable_probs=observable, action=action,
                      reward=reward, q=q, context_shift=float(period * drift), policy_label=policy.label)


def recorded_propensities(logs: Deployment, cfg: dict, seed: int, round_index: int) -> np.ndarray:
    """The propensities the analyst is handed, which a stress test can make wrong.

    * ``pscore_noise`` (sigma): each recorded propensity is the true one times exp(sigma * z),
      z standard normal, capped at 1. Random error that is unrelated to the action or the reward.
    * ``pscore_power`` (gamma): the whole logging distribution is recorded as p^gamma, renormalised.
      Below 1 the log claims the policy explored more than it did; above 1, less. This is
      systematic error: it is largest exactly where the policy was most decided.

    With neither set (the default) the true propensities are returned unchanged.
    """
    rows = np.arange(logs.n)
    pscore = logs.observable_probs[rows, logs.action]
    power = float(cfg.get("pscore_power", 1.0) or 1.0)
    if power != 1.0:
        tilted = logs.observable_probs ** power
        pscore = (tilted / tilted.sum(axis=1, keepdims=True))[rows, logs.action]
    noise = float(cfg.get("pscore_noise", 0.0) or 0.0)
    if noise > 0:
        pscore = np.minimum(pscore * np.exp(noise * stream(seed, 26, round_index).normal(size=logs.n)), 1.0)
    return pscore


def refit_policy(history: List[Deployment], *, beta: float, epsilon: float, label: str) -> SoftmaxLinearPolicy:
    """Fit a reward model on the deployed policy's own logs and act on it."""
    x = np.vstack([d.x for d in history])
    action = np.concatenate([d.action for d in history])
    reward = np.concatenate([d.reward for d in history])
    model = PerActionModel(history[0].probs.shape[1]).fit(x, action, reward)
    return SoftmaxLinearPolicy(model.coef, model.intercept, beta, epsilon, label=label)


def world_from_config(cfg: dict, seed: int, confounding: float = 0.0) -> World:
    # ``base_logit`` is not a lab setting. Validation runs set it to study worlds where reward is rare.
    return World(WorldSpec(
        n_actions=int(cfg["n_actions"]), dim_context=int(cfg["dim_context"]),
        nonlinearity=float(cfg["nonlinearity"]), confounding=float(confounding), seed=int(seed),
        base_logit=float(cfg.get("base_logit", WorldSpec.base_logit)),
    ))


def old_policy_from_config(world: World, cfg: dict, seed: int, hidden_strength: float = 0.0) -> SoftmaxLinearPolicy:
    return model_policy(world, noise=float(cfg["old_noise"]), beta=float(cfg["old_beta"]),
                        epsilon=float(cfg["epsilon"]), rng=stream(seed, 11),
                        hidden_strength=hidden_strength, label="Old policy")


def challenger_from_config(world: World, cfg: dict, seed: int) -> Optional[Policy]:
    """The fixed new policy, or ``None`` when the new policy is a refit built from logs."""
    kind = cfg.get("new_kind", "model")
    if kind == "uniform":
        return UniformPolicy(world.spec.n_actions, label="New policy (uniform random)")
    if kind == "refit":
        return None
    return model_policy(world, noise=float(cfg["new_noise"]), beta=float(cfg["new_beta"]),
                        epsilon=float(cfg["epsilon"]), rng=stream(seed, 12), label="New policy (a different model)")


def _call(low: Optional[float], high: Optional[float], point: float) -> str:
    """Read an interval as a decision."""
    if low is None or high is None:
        return "improved" if point > 0 else "worse" if point < 0 else "inconclusive"
    if low > 0:
        return "improved"
    if high < 0:
        return "worse"
    return "inconclusive"


_HEADLINES = {
    ("improved", "improved"): "It actually worked.",
    ("improved", "inconclusive"): "It just looked like it did.",
    ("improved", "worse"): "It looked like a win. It was a loss.",
    ("inconclusive", "improved"): "It worked, and before/after missed it.",
    ("inconclusive", "inconclusive"): "No measurable change either way.",
    ("inconclusive", "worse"): "It made things worse, and before/after missed it.",
    ("worse", "improved"): "It worked. Before/after says the opposite.",
    ("worse", "inconclusive"): "It only looked like a loss.",
    ("worse", "worse"): "It made things worse.",
}


def build_verdict(round_result: dict, ci_level: float) -> dict:
    """Plain-language answer to 'did the policy actually work?' for one round."""
    by_key = {e["key"]: e for e in round_result["estimates"]}
    naive, dr = by_key["naive"], by_key["dr"]
    naive_call = _call(naive.get("lift_low"), naive.get("lift_high"), naive["lift"])
    dr_call = _call(dr.get("lift_low"), dr.get("lift_high"), dr["lift"])
    flag = round_result["diagnostics"]["flag"]["level"]
    true_lift = round_result["truth"]["lift"]
    covers = None
    if dr.get("lift_low") is not None:
        covers = bool(dr["lift_low"] <= true_lift <= dr["lift_high"])
    return {
        "headline": _HEADLINES[(naive_call, dr_call)],
        "naive_call": naive_call,
        "counterfactual_call": dr_call,
        "naive_lift": naive["lift"],
        "naive_lift_low": naive.get("lift_low"),
        "naive_lift_high": naive.get("lift_high"),
        "dr_lift": dr["lift"],
        "dr_lift_low": dr.get("lift_low"),
        "dr_lift_high": dr.get("lift_high"),
        "true_lift": true_lift,
        "dr_interval_covers_truth": covers,
        "flag_level": flag,
        "ci_level": ci_level,
    }


def evaluate_round(*, logs: Deployment, target: Policy, after: Deployment, cfg: dict, seed: int,
                   round_index: int, rank_candidates: Optional[List[Policy]] = None,
                   progress: ProgressFn = _noop, span=(0.0, 1.0),
                   inspect: Optional[Callable[[dict], None]] = None) -> dict:
    """Run the pipeline on one deployment round and score it against truth.

    ``inspect``, when given, is called once with the round's working arrays (the logs, the
    per-round estimator terms, the weights and the result). Studies that need more than the
    summary, such as interval methods that pool several rounds, use it; the site does not.
    """
    start, width = span[0], span[1] - span[0]
    ci_level = float(cfg["ci_level"])
    data = logs.logged()
    data.pscore = recorded_propensities(logs, cfg, seed, round_index)
    target_probs = target.probs(logs.x)

    progress("gate", start + 0.15 * width, "Fitting the reward model")
    if cfg.get("reward_model", "fitted") == "constant":
        # A deliberately wrong reward model: one number for every context and action. By default it is the
        # logged average, which is wrong in shape but right in level, the mildest way to be wrong. A study can
        # set the level as well (``reward_model_level``).
        level = cfg.get("reward_model_level")
        q_hat = np.full((logs.n, data.n_actions), logs.mean_reward if level is None else float(level))
    else:
        q_hat = fit_reward_model(data, n_folds=int(cfg["n_folds"]), rng=stream(seed, 21, round_index))
        shift = int(cfg.get("reward_model_shift") or 0)
        if shift:
            # Study only: the fitted model with its action columns moved along, so that it credits each
            # action with another action's reward.
            q_hat = np.roll(q_hat, shift, axis=1)
    progress("estimate", start + 0.45 * width, "Running the estimators")
    result = evaluate_target(
        data, target_probs, q_hat, clip=float(cfg["clip"]), n_bootstrap=int(cfg["n_bootstrap"]),
        ci_level=ci_level, rng=stream(seed, 22, round_index), logging_probs=logs.observable_probs,
    )
    progress("bootstrap", start + 0.8 * width, "Resampling the after period")

    truth_target = logs.value_of(target_probs)
    truth_logging = logs.value_of(logs.probs)
    true_lift = truth_target - truth_logging

    # Naive before/after: the realised average once the new policy is live, on drifted contexts.
    naive_value = after.mean_reward
    naive_row = {
        "key": "naive", "label": ESTIMATOR_INFO["naive"]["label"], "short": "Naive",
        "family": ESTIMATOR_INFO["naive"]["family"], "value": naive_value, "low": None, "high": None,
        "se": None, "lift": naive_value - logs.mean_reward, "lift_low": None, "lift_high": None,
    }
    replicates = result.pop("_replicates")
    terms, meta = result.pop("_terms"), result.pop("_meta")
    if replicates is not None:
        n_boot = len(replicates["logged"])
        after_rep = bootstrap_means(after.reward[:, None], n_boot, stream(seed, 23, round_index))[:, 0]
        ci = percentile_interval(after_rep, ci_level)
        if ci:
            naive_row.update(ci)
        lift_ci = percentile_interval(after_rep - replicates["logged"], ci_level)
        if lift_ci:
            naive_row.update({"lift_low": lift_ci["low"], "lift_high": lift_ci["high"]})

    estimates = [naive_row] + result["estimates"]
    for row in estimates:
        row["error"] = row["value"] - truth_target
        row["relative_error"] = abs(row["error"]) / abs(truth_target) if truth_target else None
        row["covers"] = (bool(row["low"] <= truth_target <= row["high"]) if row["low"] is not None else None)
        row["width"] = (row["high"] - row["low"]) if row["low"] is not None else None
        row["lift_error"] = row["lift"] - true_lift
        row["lift_covers"] = (bool(row["lift_low"] <= true_lift <= row["lift_high"])
                              if row["lift_low"] is not None else None)

    out = {
        "round": round_index + 1,
        "period": logs.period,
        "n": logs.n,
        "context_shift": logs.context_shift,
        "logging_policy": logs_policy_summary(logs),
        "target_policy": {**target.describe(logs.x), "label": target.label},
        "truth": {"target": truth_target, "logging": truth_logging, "lift": true_lift},
        "observed": {
            "before": logs.mean_reward,
            "before_low": result["logged_average"]["low"],
            "before_high": result["logged_average"]["high"],
            "after": after.mean_reward,
            "after_context_shift": after.context_shift,
        },
        "estimates": estimates,
        "diagnostics": result["diagnostics"],
        "shrinkage_lambda": result["shrinkage_lambda"],
    }
    out["verdict"] = build_verdict(out, ci_level)

    if rank_candidates:
        out["ranking"] = rank_policies(logs, data, q_hat, rank_candidates + [target], float(cfg["clip"]))
    if inspect is not None:
        inspect({"seed": seed, "round_index": round_index, "logs": logs, "after": after, "target": target,
                 "target_probs": target_probs, "q_hat": q_hat, "terms": terms, "meta": meta, "result": out})
    progress("evaluate", start + width, "Scored against the exact counterfactual")
    return out


def logs_policy_summary(logs: Deployment) -> dict:
    p = logs.probs
    entropy = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    return {
        "label": logs.policy_label,
        "mean_top_probability": float(p.max(axis=1).mean()),
        "effective_actions": float(np.exp(entropy).mean()),
        "min_probability": float(logs.observable_probs.min()),
    }


def rank_policies(logs: Deployment, data: LoggedData, q_hat: np.ndarray, candidates: List[Policy],
                  clip: float) -> dict:
    """Does each estimator order a set of candidate policies the way the truth does?"""
    truths, estimates = [], {k: [] for k in OPE_KEYS}
    for policy in candidates:
        probs = policy.probs(logs.x)
        truths.append(logs.value_of(probs))
        points = estimate_points(data, probs, q_hat, clip)
        for k in OPE_KEYS:
            estimates[k].append(points[k])
    best = int(np.argmax(truths))
    out = {"n_candidates": len(candidates), "spearman": {}, "picks_winner": {}}
    for k in OPE_KEYS:
        values = np.asarray(estimates[k])
        if np.all(np.isfinite(values)) and np.ptp(values) > 0:
            rho = float(spearmanr(truths, values)[0])
        else:
            rho = None
        out["spearman"][k] = rho
        out["picks_winner"][k] = bool(int(np.nanargmax(values)) == best) if np.any(np.isfinite(values)) else False
    return out


def simulate(cfg: dict, *, seed: Optional[int] = None, rank: bool = False,
             progress: ProgressFn = _noop, should_stop: Callable[[], bool] = lambda: False,
             inspect: Optional[Callable[[dict], None]] = None) -> List[dict]:
    """Run every deployment round for one seed and return the per-round results."""
    seed = int(cfg["seed"] if seed is None else seed)
    closed_loop = cfg.get("mode", "closed_loop") == "closed_loop"
    n_rounds = int(cfg["n_deployments"]) if closed_loop else 1
    n, drift, epsilon = int(cfg["n_rounds"]), float(cfg["drift"]), float(cfg["epsilon"])

    world = world_from_config(cfg, seed)
    incumbent: Policy = old_policy_from_config(world, cfg, seed)
    challenger = challenger_from_config(world, cfg, seed)
    candidates = oracle_family(world, RANKING_BETAS) if rank else None

    progress("world", 0.02, "Logging rounds under the old policy")
    logs = deploy(world, incumbent, period=0, n=n, drift=drift, rng=stream(seed, 31, 0))
    history = [logs]
    rounds: List[dict] = []
    for t in range(n_rounds):
        if should_stop():
            break
        next_incumbent = None
        if closed_loop:
            beta = float(cfg["old_beta"]) * (1.0 + float(cfg["refit_greediness"]) * (t + 1))
            memory = history if cfg.get("refit_memory", "all") == "all" else history[-1:]
            next_incumbent = refit_policy(memory, beta=beta, epsilon=epsilon, label=f"Refit {t + 1}")

        if challenger is not None:
            target: Policy = challenger
        elif closed_loop:
            target = next_incumbent
            target.label = f"New policy (refit {t + 1} of the deployed policy)"
        else:
            target = refit_policy(history, beta=float(cfg["new_beta"]), epsilon=epsilon,
                                  label="New policy (the old policy refit on its own logs)")

        # The branch where the new policy goes live next period: the source of the naive number.
        next_logs = None
        if closed_loop and target is next_incumbent:
            after = next_logs = deploy(world, target, period=t + 1, n=n, drift=drift, rng=stream(seed, 31, t + 1))
        else:
            after = deploy(world, target, period=t + 1, n=n, drift=drift, rng=stream(seed, 32, t + 1))
            if closed_loop and t < n_rounds - 1:
                next_logs = deploy(world, next_incumbent, period=t + 1, n=n, drift=drift,
                                   rng=stream(seed, 31, t + 1))

        span = (0.05 + 0.95 * t / n_rounds, 0.05 + 0.95 * (t + 1) / n_rounds)
        rounds.append(evaluate_round(logs=logs, target=target, after=after, cfg=cfg, seed=seed,
                                     round_index=t, rank_candidates=candidates, progress=progress, span=span,
                                     inspect=inspect))
        if next_logs is not None:
            logs = next_logs
            history.append(next_logs)
    return rounds


def worst_flag(rounds: List[dict]) -> str:
    order = {"reliable": 0, "caution": 1, "unreliable": 2}
    return max((r["diagnostics"]["flag"]["level"] for r in rounds), key=lambda lv: order[lv])


def summarise(rounds: List[dict]) -> dict:
    """Headline numbers shown in lists of saved runs."""
    first = rounds[0]
    by_key = {e["key"]: e for e in first["estimates"]}
    return {
        "truth": first["truth"]["target"],
        "true_lift": first["truth"]["lift"],
        "naive_error": by_key["naive"]["error"],
        "dr_error": by_key["dr"]["error"],
        "naive_lift": by_key["naive"]["lift"],
        "dr_lift": by_key["dr"]["lift"],
        "headline": first["verdict"]["headline"],
        "flag": worst_flag(rounds),
        "rounds": len(rounds),
    }


def run_simulation(cfg: dict, progress: ProgressFn = _noop,
                   should_stop: Callable[[], bool] = lambda: False) -> dict:
    """Entry point for the lab."""
    started = time.perf_counter()
    rounds = simulate(cfg, progress=progress, should_stop=should_stop)
    return {
        "kind": "simulation",
        "config": cfg,
        "stages": [{"key": k, "label": v} for k, v in STAGES],
        "rounds": rounds,
        "summary": summarise(rounds),
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }
