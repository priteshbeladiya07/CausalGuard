"""The statistics used to judge the engine: exact intervals, seed-level resampling, the flag as a classifier."""
import numpy as np
import pytest

from causalguard.engine.validation import (auc, average_precision, best_rule, clopper_pearson, confusion,
                                           design_effect, group_bootstrap, pr_curve, rate, rmse, summarise_errors)


def test_clopper_pearson_matches_published_values_and_edge_cases():
    # 86 of 100: the quoted "86% coverage" is compatible with anything from 78% to 92%.
    low, high = clopper_pearson(86, 100)
    assert low == pytest.approx(0.7763, abs=5e-4) and high == pytest.approx(0.9213, abs=5e-4)
    # Zero of n: the upper limit is 1 - (alpha/2)^(1/n), the "rule of three" made exact.
    assert clopper_pearson(0, 11) == (0.0, pytest.approx(1 - 0.025 ** (1 / 11)))
    assert clopper_pearson(11, 11) == (pytest.approx(0.025 ** (1 / 11)), 1.0)
    assert clopper_pearson(0, 0) == (0.0, 1.0)
    wide, narrow = clopper_pearson(5, 10), clopper_pearson(500, 1000)
    assert (wide[1] - wide[0]) > 5 * (narrow[1] - narrow[0])
    assert clopper_pearson(5, 10, level=0.99)[0] < clopper_pearson(5, 10, level=0.90)[0]


def test_exact_interval_has_at_least_nominal_coverage():
    rng = np.random.default_rng(0)
    p, n, hits = 0.93, 100, 0
    for _ in range(4000):
        low, high = clopper_pearson(rng.binomial(n, p), n)
        hits += low <= p <= high
    assert hits / 4000 >= 0.95


def test_rate_reports_count_interval_and_handles_empty_input():
    r = rate([True, True, False, True])
    assert r["rate"] == 0.75 and r["k"] == 3 and r["n"] == 4 and r["low"] < 0.75 < r["high"]
    assert rate([])["rate"] is None


def test_group_bootstrap_widens_when_evaluations_inside_a_seed_move_together():
    rng = np.random.default_rng(1)
    seeds = np.repeat(np.arange(60), 5)
    shared = np.repeat(rng.normal(size=60), 5)            # one draw per seed, copied to its five rounds
    independent = rng.normal(size=300)
    def width(values):
        ci = group_bootstrap(seeds, lambda i: values[i].mean(), n_boot=1500, rng=np.random.default_rng(2))
        return ci["high"] - ci["low"]

    assert width(shared) > 1.7 * width(independent)        # sqrt(5) = 2.2 in theory
    ci = group_bootstrap(seeds, lambda i: independent[i].mean(), n_boot=500, rng=np.random.default_rng(3))
    assert ci["low"] <= ci["value"] <= ci["high"] and ci["n_groups"] == 60


def test_design_effect_separates_shared_from_independent_variation():
    rng = np.random.default_rng(4)
    seeds = np.repeat(np.arange(200), 5)
    shared = np.repeat(rng.normal(size=200), 5)
    assert design_effect(seeds, shared)["icc"] == pytest.approx(1.0)
    assert design_effect(seeds, shared)["design_effect"] == pytest.approx(5.0)
    free = design_effect(seeds, rng.normal(size=1000))
    assert abs(free["icc"]) < 0.1 and 0.6 < free["design_effect"] < 1.4


def test_confusion_matrix_precision_and_recall():
    flagged = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    failed = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    c = confusion(flagged, failed)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (3, 1, 1, 5) and c["n"] == 10
    assert c["precision"] == 0.75 and c["recall"] == 0.75 and c["f1"] == pytest.approx(0.75)
    assert c["flagged_share"] == 0.4 and c["failure_rate"] == 0.4
    assert c["failure_rate_flagged"] == 0.75 and c["failure_rate_unflagged"] == pytest.approx(1 / 6)
    assert c["precision_ci"][0] < 0.75 < c["precision_ci"][1]
    nothing = confusion([0, 0, 0], [1, 0, 0])
    assert nothing["precision"] is None and nothing["recall"] == 0.0 and nothing["f1"] == 0.0
    everything = confusion([1, 1, 1], [1, 0, 0])
    assert everything["recall"] == 1.0 and everything["precision"] == pytest.approx(1 / 3)


def test_pr_curve_sweeps_every_threshold_and_groups_ties():
    score = [0.9, 0.8, 0.8, 0.3, 0.1]
    failed = [1, 0, 1, 0, 1]
    curve = pr_curve(score, failed)
    assert [p["threshold"] for p in curve] == [0.9, 0.8, 0.3, 0.1]       # the two 0.8s are one point
    assert curve[0]["precision"] == 1.0 and curve[0]["recall"] == pytest.approx(1 / 3)
    assert curve[1]["precision"] == pytest.approx(2 / 3) and curve[1]["recall"] == pytest.approx(2 / 3)
    assert curve[-1]["recall"] == 1.0 and curve[-1]["flagged_share"] == 1.0
    assert curve[-1]["precision"] == pytest.approx(0.6)                   # flag everything: the base rate


def test_ranking_scores_agree_with_hand_calculation():
    perfect = [3, 2, 1, 0], [1, 1, 0, 0]
    assert auc(*perfect) == 1.0 and average_precision(*perfect) == 1.0
    reverse = [0, 1, 2, 3], [1, 1, 0, 0]
    assert auc(*reverse) == 0.0
    assert average_precision([4, 3, 2, 1], [1, 0, 1, 0]) == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))
    assert auc([1, 2, 3], [0, 0, 0]) is None and average_precision([1, 2, 3], [0, 0, 0]) is None
    rng = np.random.default_rng(5)
    noise = rng.normal(size=4000), rng.random(4000) < 0.3
    assert auc(*noise) == pytest.approx(0.5, abs=0.03)
    assert average_precision(*noise) == pytest.approx(0.3, abs=0.04)      # an uninformative score earns the base rate


def test_best_rule_maximises_f1_and_prefers_the_rule_that_flags_fewer():
    rng = np.random.default_rng(6)
    n = 2000
    a, b = rng.random(n), rng.random(n)
    failed = (a < 0.2) | (b > 0.9)                       # two separate causes of failure

    def candidates():
        for ta in (None, 0.1, 0.2, 0.3):
            for tb in (None, 0.8, 0.9, 0.95):
                low = np.zeros(n, dtype=bool) if ta is None else a < ta
                high = np.zeros(n, dtype=bool) if tb is None else b > tb
                yield (ta, tb), low | high

    best = best_rule(candidates(), failed)
    assert best["rule"] == (0.2, 0.9) and best["f1"] == 1.0 and best["fp"] == 0 and best["fn"] == 0
    # When only one cause exists, the second threshold is left switched off.
    only_a = best_rule(candidates(), a < 0.2)
    assert only_a["rule"] == (0.2, None)
    # Two rules with the same F1: the one that flags fewer evaluations wins.
    y = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    tie = best_rule([("wide", np.array([1, 1, 1, 1, 0, 0], bool)), ("narrow", np.array([1, 0, 0, 0, 0, 0], bool))], y)
    assert tie["rule"] == "narrow" and tie["f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        best_rule([], y)


def test_error_summary_reports_intervals_per_estimator():
    rng = np.random.default_rng(7)
    seeds = np.repeat(np.arange(100), 5)
    truths = np.full(500, 0.7)
    errors = rng.normal(0.0, 0.02, size=500)
    out = summarise_errors(seeds, errors, truths, rng=np.random.default_rng(8), n_boot=400)
    assert out["rmse"]["value"] == pytest.approx(rmse(errors))
    assert out["rmse"]["low"] < out["rmse"]["value"] < out["rmse"]["high"]
    # 500 independent errors with sd 0.02: the RMSE's standard error is 0.02 / sqrt(1000).
    assert out["rmse"]["high"] - out["rmse"]["low"] == pytest.approx(2 * 1.96 * 0.02 / np.sqrt(1000), rel=0.25)
    assert abs(out["bias"]["value"]) < 0.003 and out["bias"]["low"] < out["bias"]["value"] < out["bias"]["high"]
    assert out["failure"]["n"] == 500 and out["failure"]["rate"] == pytest.approx(np.mean(np.abs(errors) / 0.7 > 0.05))


def test_summaries_refuse_or_survive_degenerate_input():
    from causalguard.engine import validation as V

    assert V.pr_curve([], []) == [] and V.average_precision([], []) is None
    with pytest.raises(ValueError):
        V.clopper_pearson(5, 3)                                     # more successes than trials
    with pytest.raises(ValueError):
        V.clopper_pearson(-1, 3)
    one_group = V.design_effect(np.zeros(6), np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0]))
    assert one_group["icc"] is None and one_group["design_effect"] is None      # one seed says nothing about seeds
