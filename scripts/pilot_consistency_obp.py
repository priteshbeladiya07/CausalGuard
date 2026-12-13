"""Can obp's own synthetic generator reproduce the pilot quoted in the abstract?

The abstract's pilot: obp synthetic data, 20 seeds of 5,000 logged rounds, true value of the new
policy 0.710, naive average off by 0.126, doubly robust off by 0.010. The script that produced
it is not in this repository. This one runs obp's generator in every natural configuration
(252 of them) and prints the closest. Needs obp (see scripts/crosscheck_obp.py for the setup):

    .venv-obp/bin/python scripts/pilot_consistency_obp.py

Result on obp 0.5.5: no configuration gives all three numbers. The closest are
0.686 / 0.130 / 0.009 and 0.697 / 0.149 / 0.010, and the largest true value any of them reaches
is 0.697. So if the pilot ran on obp's generator it used settings that cannot be recovered from
the abstract. scripts/pilot_consistency_lab.py asks the other question, and finds the pilot's
numbers within reach of this repository's own simulator at a larger drift. See "Pilot
consistency" in RESULTS.md.
"""
import itertools
import warnings

import numpy as np

warnings.simplefilter("ignore")
from obp.dataset import SyntheticBanditDataset, logistic_reward_function  # noqa: E402
from obp.ope import DoublyRobust, RegressionModel  # noqa: E402
from obp.utils import softmax  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

N, SEEDS, PILOT = 5000, range(20), np.array([0.710, 0.126, 0.010])


def new_policies(q: np.ndarray) -> dict:
    """Candidate 'new' policies built from the true expected reward, as obp's examples do."""
    n, k = q.shape
    greedy = np.zeros_like(q)
    greedy[np.arange(n), q.argmax(1)] = 1.0
    out = {f"softmax, beta {b}": softmax(b * q) for b in (1, 3, 5, 10)}
    out["greedy"] = greedy
    out.update({f"epsilon-greedy, {eps}": (1 - eps) * greedy + eps / k for eps in (0.1, 0.2, 0.3)})
    out["uniform"] = np.full_like(q, 1.0 / k)
    return out


def main() -> None:
    rows = {}
    for n_actions, beta in itertools.product((10, 6, 5, 3), (-3, -2, -1, 0, 1, 2, 3)):
        per_policy = {}
        for seed in SEEDS:
            data = SyntheticBanditDataset(n_actions=n_actions, dim_context=5, beta=beta, reward_type="binary",
                                          reward_function=logistic_reward_function, random_state=seed)
            fb = data.obtain_batch_bandit_feedback(n_rounds=N)
            model = RegressionModel(n_actions=n_actions, base_model=LogisticRegression(max_iter=1000, random_state=seed))
            q_hat = model.fit_predict(context=fb["context"], action=fb["action"], reward=fb["reward"], n_folds=3,
                                      random_state=seed)
            for name, pi in new_policies(fb["expected_reward"]).items():
                truth = float(np.mean(np.sum(pi * fb["expected_reward"], axis=1)))
                dr = DoublyRobust().estimate_policy_value(reward=fb["reward"], action=fb["action"], pscore=fb["pscore"],
                                                          action_dist=pi[:, :, None],
                                                          estimated_rewards_by_reg_model=q_hat)
                per_policy.setdefault(name, []).append((truth, abs(fb["reward"].mean() - truth), abs(dr - truth)))
        for name, values in per_policy.items():
            rows[(n_actions, beta, name)] = np.mean(values, axis=0)
    ranked = sorted(rows.items(), key=lambda kv: np.abs(kv[1] - PILOT).sum())
    print(f"pilot: true value {PILOT[0]:.3f}, naive off by {PILOT[1]:.3f}, doubly robust off by {PILOT[2]:.3f}")
    print(f"closest 8 of {len(rows)} obp configurations (20 seeds x {N:,} rounds each):")
    for (k, beta, name), v in ranked[:8]:
        print(f"  {k:2d} actions, behaviour beta {beta:+d}, new policy {name:20s} -> {v[0]:.3f}  {v[1]:.3f}  {v[2]:.3f}")
    print(f"largest true value reached by any configuration: {max(v[0] for v in rows.values()):.3f}")


if __name__ == "__main__":
    main()
