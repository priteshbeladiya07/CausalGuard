"""The estimators against an independent implementation, written here from the definitions.

The other test files check properties (unbiasedness, coverage, known answers). These pin the
arithmetic itself, so that a one-line slip (a cap applied where it should not be, a ratio not
recomputed, a model that saw the round it predicts) cannot pass unnoticed.
"""
import math

import numpy as np
import pytest
from scipy import stats

from causalguard.engine import estimators as E
from causalguard.engine.bootstrap import bootstrap_estimators
from causalguard.engine.pipeline import LoggedData, evaluate_target
from causalguard.engine.reward_model import cross_fit_predict, cross_fit_reduce
from causalguard.engine.validation import auc


def random_problem(rng, n=None, k=None):
    n = int(rng.integers(5, 1500)) if n is None else n
    k = int(rng.integers(2, 9)) if k is None else k
    logging = np.clip(rng.dirichlet(np.full(k, rng.choice([0.05, 0.3, 1.0, 5.0])), size=n), 1e-4, None)
    logging /= logging.sum(axis=1, keepdims=True)
    target = rng.dirichlet(np.full(k, rng.choice([0.05, 0.3, 1.0])), size=n)
    action = (rng.random(n)[:, None] > np.cumsum(logging, axis=1)).sum(axis=1).clip(0, k - 1)
    q_true = rng.random((n, k))
    reward = (rng.random(n) < q_true[np.arange(n), action]).astype(float)
    q_hat = np.clip(q_true + rng.normal(0, rng.choice([0.0, 0.2, 0.5]), size=(n, k)), 0, 1)
    return dict(reward=reward, action=action, pscore=logging[np.arange(n), action], target_probs=target, q_hat=q_hat)


def by_the_definitions(p, clip):
    """DM, IPW, SNIPW and DR straight from their formulas."""
    n = len(p["reward"])
    rows = np.arange(n)
    w = p["target_probs"][rows, p["action"]] / p["pscore"]
    cap = np.inf if clip is None else (math.sqrt(n) if clip == 0 else clip)
    capped = np.minimum(w, cap)
    dm_terms = (p["target_probs"] * p["q_hat"]).sum(axis=1)
    q_logged = p["q_hat"][rows, p["action"]]
    values = {
        "dm": dm_terms.mean(),
        "ipw": (capped * p["reward"]).mean(),                           # the cap applies to IPW ...
        "snipw": (w * p["reward"]).sum() / w.sum(),                     # ... not to SNIPW, which normalises instead
        "dr": (dm_terms + capped * (p["reward"] - q_logged)).mean(),    # ... and to the correction term of DR
    }
    return values, w, dm_terms, q_logged


def slope(reward, w, q_logged, dm_terms, candidates, quantile):
    """SLOPE (Su, Srinath and Krishnamurthy 2020), typed again from obp's ``_tune_hyperparam_with_slope``,
    with the t quantile that sets the width of the confidence band left as an argument."""
    n = len(reward)
    estimates, widths = [], []
    for lam in candidates:
        shrunk = w if not np.isfinite(lam) else lam * w / (w ** 2 + lam)
        terms = dm_terms + shrunk * (reward - q_logged)
        estimates.append(terms.mean())
        widths.append(np.sqrt(terms.var(ddof=1) / n) * stats.t.ppf(quantile, n - 1))
    order = np.argsort(widths)[::-1]                                    # widest interval (least shrinkage) first
    kept_estimates, kept_widths = [], []
    for i, j in enumerate(order):
        fits = all(abs(e - estimates[j]) <= widths[j] + (np.sqrt(6) - 1) * c for e, c in zip(kept_estimates, kept_widths))
        if not fits:
            return candidates[order[i - 1]]
        kept_estimates.append(estimates[j])
        kept_widths.append(widths[j])
    return candidates[order[-1]]


def test_estimators_equal_their_definitions_on_random_problems():
    rng = np.random.default_rng(0)
    caps_that_bite = 0
    for trial in range(120):
        p = random_problem(rng)
        clip = [None, 0, 20.0, 1.0, 3.7, 1000.0][trial % 6]
        terms, meta = E.build_terms(**p, clip=clip)
        got = E.point_estimates(terms)
        want, w, dm_terms, q_logged = by_the_definitions(p, clip)
        for key in want:
            assert got[key] == pytest.approx(want[key], rel=1e-12, abs=1e-12), (trial, key, clip)
        cap = None if clip is None else (math.sqrt(len(w)) if clip == 0 else clip)
        assert meta["clip"] == (None if cap is None else pytest.approx(cap))
        caps_that_bite += int(cap is not None and bool(np.any(w > cap)))
        # DR with shrinkage: the same sum with every weight shrunk by the tuned amount, never capped.
        lam = np.inf if meta["shrinkage_lambda"] is None else meta["shrinkage_lambda"]
        shrunk = w if not np.isfinite(lam) else lam * w / (w ** 2 + lam)
        assert got["dros"] == pytest.approx((dm_terms + shrunk * (p["reward"] - q_logged)).mean(), rel=1e-12, abs=1e-12)
    assert caps_that_bite >= 30            # the cap really was in play, so "IPW and DR are capped, SNIPW is not" was tested


def shrinkage_problem(rng):
    """Logs on which shrinking the weights costs visible bias: skewed logging, a target that leans the
    other way, and a reward model with nothing in it. Different levels of shrinkage then win."""
    n, k = int(rng.choice([3000, 10000, 30000])), int(rng.integers(3, 8))
    logits = rng.normal(0, rng.choice([0.5, 1.5, 3.0]), size=(n, k))
    logging = np.exp(logits)
    logging = np.clip(logging / logging.sum(axis=1, keepdims=True), 1e-4, None)
    logging /= logging.sum(axis=1, keepdims=True)
    target = np.exp(-logits * rng.choice([0.0, 0.5, 1.0]))
    target /= target.sum(axis=1, keepdims=True)
    action = (rng.random(n)[:, None] > np.cumsum(logging, axis=1)).sum(axis=1).clip(0, k - 1)
    q_true = np.clip(0.2 + 0.6 * rng.random((1, k)) + rng.normal(0, 0.05, (n, k)), 0, 1)
    reward = (rng.random(n) < q_true[np.arange(n), action]).astype(float)
    return dict(reward=reward, action=action, pscore=logging[np.arange(n), action], target_probs=target,
                q_hat=np.full((n, k), rng.choice([0.0, 0.3])))


def test_shrinkage_is_tuned_by_slope_with_a_two_sided_band_and_by_obps_band_on_request():
    # The default band is two-sided at 0.05 (the 97.5% quantile). obp's default is one-sided at 0.1 (the 90%
    # quantile), which tune_shrinkage gives with delta=0.2. scripts/crosscheck_obp.py checks that against obp itself.
    rng = np.random.default_rng(1)
    chosen, differ = set(), 0
    for trial in range(60):
        p = shrinkage_problem(rng)
        terms, meta = E.build_terms(**p, clip=None)
        _, w, dm_terms, q_logged = by_the_definitions(p, None)
        grid = list(E.SHRINKAGE_GRID)
        got = np.inf if meta["shrinkage_lambda"] is None else meta["shrinkage_lambda"]
        assert got == slope(p["reward"], w, q_logged, dm_terms, grid, 0.975), trial
        narrow, _ = E.tune_shrinkage(p["reward"], w, q_logged, dm_terms, delta=0.2)
        assert narrow == slope(p["reward"], w, q_logged, dm_terms, grid, 0.90), trial
        assert narrow >= got                                     # the narrower band never shrinks more
        chosen.add(got)
        differ += int(narrow != got)
    assert len(chosen) >= 4                # several levels get chosen, so the rule itself was exercised
    assert differ >= 3                     # and the two bands really do part company on some logs


def test_snipw_is_recomputed_as_a_ratio_in_every_resample():
    rng = np.random.default_rng(2)
    n, n_boot = 300, 400
    w = rng.lognormal(0, 1.5, n)
    reward = (rng.random(n) < 0.3).astype(float)
    terms = {"logged": reward, "dm": np.zeros(n), "ipw": w * reward, "dr": w * reward, "dros": w * reward,
             "snipw_num": w * reward, "snipw_den": w}
    got = bootstrap_estimators(terms, n_boot, np.random.default_rng(9))["snipw"]
    index = np.random.default_rng(9).integers(0, n, size=(n_boot, n))          # the same draws, taken row by row
    as_a_ratio = (w * reward)[index].sum(axis=1) / w[index].sum(axis=1)
    with_the_total_held_fixed = (w * reward)[index].mean(axis=1) / w.mean()
    assert np.allclose(got, as_a_ratio, rtol=1e-12, atol=1e-12)
    assert np.abs(got - with_the_total_held_fixed).max() > 0.01                # and that is a different number


class RecordingModel:
    """A stand-in reward model that remembers which rounds it was fitted on."""
    fitted_on = []

    def fit(self, x, action, reward, position=None):
        self.rows = set(x[:, 0].astype(int).tolist())            # column 0 carries each round's own number
        RecordingModel.fitted_on.append(self.rows)
        return self

    def predict_all(self, x, position=None):
        asked = set(x[:, 0].astype(int).tolist())
        assert not (asked & self.rows), "a round was predicted by a model that was fitted on it"
        return np.zeros((x.shape[0], 3))


def test_no_round_is_predicted_by_a_model_that_saw_it():
    n = 90
    x = np.column_stack([np.arange(n), np.ones(n)]).astype(float)
    action, reward = np.arange(n) % 3, (np.arange(n) % 2).astype(float)
    RecordingModel.fitted_on = []
    q_hat = cross_fit_predict(RecordingModel, x, action, reward, n_folds=3, rng=np.random.default_rng(0))
    assert q_hat.shape == (n, 3) and len(RecordingModel.fitted_on) == 3
    assert all(len(rows) == 60 for rows in RecordingModel.fitted_on)                     # each model saw two folds of three
    assert set().union(*RecordingModel.fitted_on) == set(range(n))
    RecordingModel.fitted_on = []
    q_logged, dm = cross_fit_reduce(RecordingModel, x, action, reward, np.full((1, 3), 1 / 3), n_folds=3,
                                    rng=np.random.default_rng(0), block_rows=7)
    assert q_logged.shape == (n,) and dm.shape == (n,) and len(RecordingModel.fitted_on) == 3


def test_auc_counts_a_tie_as_half():
    rng = np.random.default_rng(3)
    for _ in range(30):
        score = rng.integers(0, 4, size=40).astype(float)                # many ties
        failed = rng.random(40) < 0.4
        if failed.all() or not failed.any():
            continue
        pairs = [(1.0 if a > b else 0.5 if a == b else 0.0) for a in score[failed] for b in score[~failed]]
        assert auc(score, failed) == pytest.approx(np.mean(pairs))
    assert auc([1.0, 1.0, 1.0, 1.0], [True, False, True, False]) == pytest.approx(0.5)


def test_the_lift_interval_is_paired_with_the_logged_average():
    # Evaluate the logging policy itself: every weight is 1, so IPW equals the logged average in every
    # resample and its lift over the logged average is exactly zero. An unpaired interval would be wide.
    rng = np.random.default_rng(4)
    n, k = 2000, 4
    probs = np.full((n, k), 1 / k)
    action = rng.integers(0, k, n)
    reward = (rng.random(n) < 0.4).astype(float)
    data = LoggedData(context=np.zeros((n, 1)), action=action, reward=reward, pscore=np.full(n, 1 / k), n_actions=k)
    result = evaluate_target(data, probs, np.zeros((n, k)), clip=None, n_bootstrap=300, ci_level=0.95,
                             rng=np.random.default_rng(5))
    ipw = next(e for e in result["estimates"] if e["key"] == "ipw")
    assert ipw["high"] - ipw["low"] > 0.03                               # the value itself is uncertain
    assert ipw["lift"] == pytest.approx(0.0, abs=1e-12)
    assert ipw["lift_low"] == pytest.approx(0.0, abs=1e-12) and ipw["lift_high"] == pytest.approx(0.0, abs=1e-12)
