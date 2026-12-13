"""Compare CausalGuard's estimators with the Open Bandit Pipeline's, number for number.

CausalGuard implements its estimators in NumPy; obp is the reference implementation the
abstract names. This script needs obp installed (obp 0.5.5 runs on Python 3.8 or 3.9):

    python -m venv .venv-obp && .venv-obp/bin/pip install obp==0.5.5
    .venv-obp/bin/python scripts/crosscheck_obp.py --data-dir data/open_bandit_dataset_small

Two comparisons, on the real Open Bandit files, for every campaign and both directions:

1. **Same inputs, two implementations.** Both are handed identical rewards, actions,
   propensities, policy and reward-model predictions. The estimates must agree to rounding
   error; the bootstrap intervals must agree to Monte Carlo error. For DR with shrinkage
   both are given the same shrinkage level here; how each *chooses* that level is compared
   separately, because the two use the same rule (SLOPE) with different confidence bands.
2. **Two independent pipelines.** obp end to end (its own loader, pre-processing, reward
   model and bootstrap) beside CausalGuard end to end. Weighting estimators must agree
   exactly; model-based ones differ slightly because the reward models differ.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import obp
        from obp.dataset import OpenBanditDataset
        from obp.ope import (DirectMethod, DoublyRobust, DoublyRobustWithShrinkage, DoublyRobustWithShrinkageTuning,
                             InverseProbabilityWeighting, OffPolicyEvaluation, RegressionModel,
                             SelfNormalizedInverseProbabilityWeighting)
        from obp.policy import BernoulliTS
        from obp.utils import estimate_confidence_interval_by_bootstrap
        from sklearn.linear_model import LogisticRegression
except ImportError as exc:                                  # pragma: no cover - depends on the environment
    raise SystemExit(f"obp is not installed here ({exc}). See the top of this file for a one-line setup.")

from causalguard.engine import params  # noqa: E402
from causalguard.engine.bootstrap import bootstrap_estimators, percentile_interval  # noqa: E402
from causalguard.engine.estimators import (SHRINKAGE_GRID, build_terms, point_estimates, resolve_clip,  # noqa: E402
                                           tune_shrinkage)
from causalguard.engine.pipeline import fit_reward_model  # noqa: E402
from causalguard.engine.real_logs import (OPEN_BANDIT_CAMPAIGNS, OPEN_BANDIT_ITEMS, load_open_bandit,  # noqa: E402
                                          prepare_real_log, run_real_log)
from causalguard.engine.simulation import stream  # noqa: E402

KEYS = ("dm", "ipw", "snipw", "dr", "dros")


def settings(args, **overrides) -> dict:
    clean, errors = params.validate("real_log", {**params.defaults("real_log"), "seed": args.seed, "clip": args.clip,
                                                 "n_bootstrap": args.n_bootstrap, **overrides})
    assert not errors, errors
    return clean


def obp_estimators(clip: float, lam):
    return {
        "dm": DirectMethod(),
        "ipw": InverseProbabilityWeighting(lambda_=clip),
        "snipw": SelfNormalizedInverseProbabilityWeighting(),
        "dr": DoublyRobust(lambda_=clip),
        "dros": DoublyRobustWithShrinkage(lambda_=np.inf if lam is None else float(lam)),
    }


def same_inputs(args, cfg, logged, reference, target_item_probs=None) -> dict:
    """Hand identical arrays to both implementations."""
    prepared = prepare_real_log(cfg, logged, reference, target_item_probs=target_item_probs)
    data, table = prepared.data, prepared.target_table
    n, k, n_positions = data.n, data.n_actions, prepared.n_positions
    q_hat = fit_reward_model(data, n_folds=int(cfg["n_folds"]), rng=stream(args.seed, 21, 0),
                             model_kind=prepared.model_kind)
    target_probs = table[data.position]
    terms, meta = build_terms(reward=data.reward, action=data.action, pscore=data.pscore,
                              target_probs=target_probs, q_hat=q_hat, clip=float(cfg["clip"]))
    ours = point_estimates(terms)
    replicates = bootstrap_estimators(terms, args.n_bootstrap, stream(args.seed, 22, 0))

    # obp's layout: action_dist and q_hat are (rounds, actions, positions); it reads each round's own position.
    action_dist = np.broadcast_to(table.T[None, :, :], (n, k, n_positions)).copy()
    q_obp = np.repeat(q_hat[:, :, None], n_positions, axis=2)
    out = {}
    for key, estimator in obp_estimators(meta["clip"], meta["shrinkage_lambda"]).items():
        kwargs = dict(reward=data.reward, action=data.action, pscore=data.pscore, position=data.position,
                      action_dist=action_dist)
        if key != "ipw" and key != "snipw":
            kwargs["estimated_rewards_by_reg_model"] = q_obp
        if key == "dm":
            kwargs = dict(position=data.position, action_dist=action_dist, estimated_rewards_by_reg_model=q_obp)
        theirs = float(estimator.estimate_policy_value(**kwargs))
        rounds = estimator._estimate_round_rewards(**kwargs)
        their_ci = estimate_confidence_interval_by_bootstrap(rounds, alpha=0.05, n_bootstrap_samples=args.n_bootstrap,
                                                             random_state=args.seed)
        our_ci = percentile_interval(replicates[key], 0.95)
        out[key] = {"causalguard": ours[key], "obp": theirs, "abs_diff": abs(ours[key] - theirs),
                    "causalguard_ci": [our_ci["low"], our_ci["high"]],
                    "obp_ci": [float(their_ci["95.0% CI (lower)"]), float(their_ci["95.0% CI (upper)"])]}
        if key in ("ipw", "dr"):
            # obp as it comes: its default is no cap on the weights. CausalGuard caps IPW and DR at sqrt(n)
            # unless told otherwise, and above obp was handed that same cap.
            default = InverseProbabilityWeighting() if key == "ipw" else DoublyRobust()
            out[key]["obp_default_no_cap"] = float(default.estimate_policy_value(**kwargs))
            out[key]["cap"] = meta["clip"]

    # How the shrinkage level is chosen. obp's tuned estimator and tune_shrinkage both run SLOPE over the same
    # grid; obp accepts a candidate inside a one-sided band at delta = 0.1, CausalGuard inside a two-sided band
    # at 0.05 (wider, so it shrinks more readily). Asked for obp's band, tune_shrinkage must pick obp's level.
    def level(lam):
        return None if lam is None or not np.isfinite(lam) else float(lam)
    tuner = DoublyRobustWithShrinkageTuning(lambdas=list(SHRINKAGE_GRID), tuning_method="slope")
    obp_value = float(tuner.estimate_policy_value(reward=data.reward, action=data.action, pscore=data.pscore,
                                                  position=data.position, action_dist=action_dist,
                                                  estimated_rewards_by_reg_model=q_obp))
    q_logged = data.reward - meta["residual"]
    with_obp_band, _ = tune_shrinkage(data.reward, meta["weights"], q_logged, terms["dm"], delta=2 * tuner.delta)
    tuning = {"causalguard_level": meta["shrinkage_lambda"], "causalguard_value": ours["dros"],
              "obp_level": level(tuner.best_hyperparam), "obp_value": obp_value, "obp_delta": float(tuner.delta),
              "causalguard_level_with_obp_band": level(with_obp_band)}
    return out, tuning


def obp_end_to_end(args, data_dir: Path, policy: str, campaign: str, action_dist_fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = OpenBanditDataset(behavior_policy=policy, campaign=campaign, data_path=data_dir)
        feedback = dataset.obtain_batch_bandit_feedback()
        action_dist = action_dist_fn(dataset, feedback)
        model = RegressionModel(n_actions=dataset.n_actions, len_list=dataset.len_list,
                                base_model=LogisticRegression(C=1.0, max_iter=1000, random_state=args.seed))
        q_hat = model.fit_predict(context=feedback["context"], action=feedback["action"], reward=feedback["reward"],
                                  position=feedback["position"], n_folds=3, random_state=args.seed)
        # A fixed shrinkage level keeps this a comparison of pipelines rather than of tuning rules.
        estimators = obp_estimators(resolve_clip(args.clip, feedback["n_rounds"]), 100.0)
        for key, estimator in estimators.items():
            estimator.estimator_name = key
        ope = OffPolicyEvaluation(bandit_feedback=feedback, ope_estimators=list(estimators.values()))
        values = ope.estimate_policy_values(action_dist=action_dist, estimated_rewards_by_reg_model=q_hat)
        intervals = ope.estimate_intervals(action_dist=action_dist, estimated_rewards_by_reg_model=q_hat,
                                           alpha=0.05, n_bootstrap_samples=args.n_bootstrap, random_state=args.seed)
    return ({k: float(v) for k, v in values.items()},
            {k: [float(v["95.0% CI (lower)"]), float(v["95.0% CI (upper)"])] for k, v in intervals.items()},
            action_dist, float(feedback["reward"].mean()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder holding bts/ and random/")
    parser.add_argument("--campaigns", nargs="+", default=list(OPEN_BANDIT_CAMPAIGNS), choices=OPEN_BANDIT_CAMPAIGNS)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--clip", type=float, default=0.0, help="0 (default) = square root of the logged rounds")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bts-simulations", type=int, default=100_000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    results = {"versions": {"python": sys.version.split()[0], "obp": obp.__version__, "numpy": np.__version__},
               "same_inputs": {}, "shrinkage_tuning": {}, "end_to_end": {}}
    worst = 0.0
    for campaign in [c for c in OPEN_BANDIT_CAMPAIGNS if c in args.campaigns]:
        n_items = OPEN_BANDIT_ITEMS[campaign]
        logs = {p: load_open_bandit(args.data_dir, p, campaign) for p in ("bts", "random")}

        # obp's own replication of bts: the sampler frozen at the Beta parameters of its starting prior.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bts = BernoulliTS(n_actions=n_items, len_list=3, is_zozotown_prior=True, campaign=campaign,
                              random_state=args.seed)
            bts_dist = bts.compute_batch_action_dist(n_sim=args.bts_simulations, n_rounds=1)[0]   # (items, positions)

        cases = {
            "bts_to_random": (settings(args, target_policy="uniform", n_items=n_items), "bts", "random", None),
            "random_to_bts": (settings(args, target_policy="reference", n_items=n_items), "random", "bts", None),
            "random_to_bts_prior": (settings(args, target_policy="uniform", n_items=n_items), "random", "bts", bts_dist.T),
        }
        for name, (cfg, logged, reference, supplied) in cases.items():
            print(f"[{campaign}] {name}: same inputs", file=sys.stderr)
            block, tuning = same_inputs(args, cfg, logs[logged], logs[reference], supplied)
            results["same_inputs"][f"{campaign}/{name}"] = block
            results["shrinkage_tuning"][f"{campaign}/{name}"] = tuning
            worst = max(worst, max(v["abs_diff"] for v in block.values()))

        for name, policy, other, dist_fn in (
            ("bts_to_random", "bts", "random",
             lambda ds, fb: np.full((fb["n_rounds"], ds.n_actions, ds.len_list), 1.0 / ds.n_actions)),
            ("random_to_bts_prior", "random", "bts",
             lambda ds, fb: np.broadcast_to(bts_dist[None], (fb["n_rounds"],) + bts_dist.shape).copy()),
        ):
            print(f"[{campaign}] {name}: independent pipelines", file=sys.stderr)
            values, intervals, _, logged_mean = obp_end_to_end(args, args.data_dir, policy, campaign, dist_fn)
            cfg = settings(args, target_policy="uniform", n_items=n_items)
            ours = run_real_log(cfg, logs[policy], logs[other],
                                target_item_probs=bts_dist.T if name == "random_to_bts_prior" else None)
            by_key = {e["key"]: e for e in ours["estimates"]}
            results["end_to_end"][f"{campaign}/{name}"] = {
                "observed": ours["observed"]["value"],
                "causalguard_shrinkage_lambda": ours["shrinkage_lambda"],
                "rows": {k: {"causalguard": by_key[k]["value"], "causalguard_ci": [by_key[k]["low"], by_key[k]["high"]],
                             "obp": values[k], "obp_ci": intervals[k]} for k in KEYS},
            }
    results["max_abs_difference_same_inputs"] = worst

    names = {"dm": "Direct method", "ipw": "IPW", "snipw": "SNIPW", "dr": "Doubly robust", "dros": "DR with shrinkage"}
    lines = ["# CausalGuard against obp " + obp.__version__, "",
             f"Python {results['versions']['python']}, NumPy {results['versions']['numpy']}. Click rates in percent.", "",
             "## Same inputs, two implementations", "",
             f"Largest absolute difference between the two implementations over every case and estimator: "
             f"**{worst:.2e}**.", "",
             "For IPW and DR both sides use the same cap on the weights, CausalGuard's default: the square root of the "
             "number of logged rounds. **obp's own default is no cap.** The last column is obp left at that default, "
             "which is what `InverseProbabilityWeighting()` and `DoublyRobust()` return when called as they come; it "
             "differs wherever a weight exceeds the cap.", "",
             "| Case | Estimator | CausalGuard | obp, same cap | Difference | CausalGuard 95% interval | obp 95% interval | "
             "obp at its default (no cap) |",
             "|---|---|---|---|---|---|---|---|"]
    for case, block in results["same_inputs"].items():
        for key in KEYS:
            v = block[key]
            default = f"{100 * v['obp_default_no_cap']:.6f}" if "obp_default_no_cap" in v else ""
            lines.append(f"| {case} | {names[key]} | {100 * v['causalguard']:.6f} | {100 * v['obp']:.6f} | "
                         f"{v['abs_diff']:.1e} | {100 * v['causalguard_ci'][0]:.4f} to {100 * v['causalguard_ci'][1]:.4f} | "
                         f"{100 * v['obp_ci'][0]:.4f} to {100 * v['obp_ci'][1]:.4f} | {default} |")
    tuned = results["shrinkage_tuning"]
    same_level = sum(v["causalguard_level"] == v["obp_level"] for v in tuned.values())
    same_band = sum(v["causalguard_level_with_obp_band"] == v["obp_level"] for v in tuned.values())
    results["shrinkage_tuning_summary"] = {"cases": len(tuned), "same_level": same_level,
                                           "same_level_with_obp_band": same_band}

    def shown(lam):
        return "none" if lam is None else f"{lam:g}"
    lines += ["", "## How the shrinkage level is chosen", "",
              "Both run SLOPE over the same grid. obp accepts a candidate inside a one-sided confidence band at "
              "delta = 0.1; CausalGuard uses a two-sided band at 0.05, which is wider, so it shrinks more readily. "
              f"The two pick the same level in **{same_level} of {len(tuned)}** cases here. Asked for obp's band "
              f"(`tune_shrinkage(..., delta=0.2)`), CausalGuard picks obp's level in **{same_band} of {len(tuned)}**.", "",
              "| Case | CausalGuard's level | obp's level | CausalGuard with obp's band | CausalGuard estimate | obp tuned estimate |",
              "|---|---|---|---|---|---|"]
    for case, v in tuned.items():
        lines.append(f"| {case} | {shown(v['causalguard_level'])} | {shown(v['obp_level'])} | "
                     f"{shown(v['causalguard_level_with_obp_band'])} | {100 * v['causalguard_value']:.6f} | "
                     f"{100 * v['obp_value']:.6f} |")
    lines += ["", "## Two independent pipelines", "",
              "obp end to end (its loader, its per-position logistic reward model, its bootstrap) beside CausalGuard "
              "end to end (additive logistic reward model). obp's IPW and DR are given CausalGuard's cap here too, and "
              "obp's shrinkage level is fixed at 100; CausalGuard's is chosen by SLOPE and shown.", "",
              "| Case | Estimator | CausalGuard | obp | CausalGuard 95% interval | obp 95% interval |", "|---|---|---|---|---|---|"]
    for case, block in results["end_to_end"].items():
        for key in KEYS:
            v = block["rows"][key]
            label = names[key] + (f" (λ = {block['causalguard_shrinkage_lambda']:g} / 100)" if key == "dros" and
                                  block["causalguard_shrinkage_lambda"] else "")
            lines.append(f"| {case} | {label} | {100 * v['causalguard']:.4f} | {100 * v['obp']:.4f} | "
                         f"{100 * v['causalguard_ci'][0]:.4f} to {100 * v['causalguard_ci'][1]:.4f} | "
                         f"{100 * v['obp_ci'][0]:.4f} to {100 * v['obp_ci'][1]:.4f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    for path, payload in ((args.out, json.dumps(results, indent=1)), (args.markdown, text)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload, encoding="utf-8")
    return 0 if worst < 1e-9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
