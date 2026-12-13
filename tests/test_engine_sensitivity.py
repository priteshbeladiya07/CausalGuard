"""The Γ sensitivity analysis: the bound solver and the planted-confounder check."""
import numpy as np
import pytest

from causalguard.engine import params
from causalguard.engine.sensitivity import (SensitivityProblem, extreme_weighted_means, msm_weight_bounds,
                                            run_sensitivity)


def config(**overrides):
    clean, errors = params.validate("sensitivity", {**params.defaults("sensitivity"), **overrides})
    assert not errors, errors
    return clean


def test_bound_solver_matches_brute_force_over_every_corner():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = 8
        y = np.sort(rng.random(n))
        low = rng.random(n) * 0.5 + 0.1
        high = low + rng.random(n) * 2
        best_min, best_max = np.inf, -np.inf
        for mask in range(2 ** n):
            w = np.array([high[i] if mask >> i & 1 else low[i] for i in range(n)])
            value = (w * y).sum() / w.sum()
            best_min, best_max = min(best_min, value), max(best_max, value)
        lower, upper = extreme_weighted_means(y, low, high)
        assert lower == pytest.approx(best_min) and upper == pytest.approx(best_max)


def test_bounds_collapse_at_gamma_one_and_widen_with_gamma():
    rng = np.random.default_rng(1)
    n = 2000
    reward = (rng.random(n) < 0.4).astype(float)
    pscore = rng.uniform(0.1, 0.6, n)
    tau = rng.uniform(0.0, 0.8, n)
    problem = SensitivityProblem(reward, tau, pscore)
    w = tau / pscore
    snipw = float((w * reward).sum() / w.sum())
    lower, upper = problem.bounds(1.0)
    assert lower == pytest.approx(snipw) and upper == pytest.approx(snipw)
    previous = (snipw, snipw)
    for gamma in (1.2, 1.5, 2.0, 4.0):
        lower, upper = problem.bounds(gamma)
        assert lower <= previous[0] + 1e-12 and upper >= previous[1] - 1e-12
        previous = (lower, upper)
    low, high = msm_weight_bounds(tau, pscore, 2.0)
    assert np.all(low <= w + 1e-12) and np.all(w <= high + 1e-12)


def test_grid_bounds_agree_with_single_gamma_bounds():
    rng = np.random.default_rng(2)
    n = 500
    problem = SensitivityProblem((rng.random(n) < 0.5).astype(float), rng.uniform(0, 1, n), rng.uniform(0.1, 0.9, n))
    gammas = np.array([1.0, 1.3, 2.5])
    problem.prepare_grid(gammas)
    lower, upper = problem.grid_bounds()
    for j, g in enumerate(gammas):
        single = problem.bounds(float(g))
        assert lower[j] == pytest.approx(single[0]) and upper[j] == pytest.approx(single[1])


def test_batched_bootstrap_bounds_match_the_general_solver():
    rng = np.random.default_rng(3)
    n = 400
    reward = (rng.random(n) < 0.35).astype(float)
    problem = SensitivityProblem(reward, rng.uniform(0, 1, n), rng.uniform(0.05, 0.9, n))
    assert problem.binary
    gammas = np.array([1.0, 1.4, 2.0, 5.0])
    problem.prepare_grid(gammas)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=6).astype(float)
    fast_lower, fast_upper = problem.grid_bounds_many(counts)
    for b in range(len(counts)):
        slow_lower, slow_upper = problem.grid_bounds(counts[b])      # sorts and scans every split
        assert np.allclose(fast_lower[b], slow_lower) and np.allclose(fast_upper[b], slow_upper)

    graded = SensitivityProblem(rng.random(n), rng.uniform(0, 1, n), rng.uniform(0.05, 0.9, n))
    assert not graded.binary                                       # non-binary rewards take the general path
    graded.prepare_grid(gammas)
    lower, upper = graded.grid_bounds_many(counts[:2])
    assert lower.shape == (2, 4) and np.all(lower <= upper + 1e-12)


def test_planted_confounder_biases_the_estimators_and_the_bound_contains_the_truth():
    r = run_sensitivity(config(n_bootstrap=100))
    truth = r["truth"]["target"]
    dr = next(e for e in r["nominal"] if e["key"] == "dr")
    assert abs(dr["error"]) > 0.02 and dr["covers"] is False      # confidently wrong
    assert abs(r["oracle"]["error"]) < abs(dr["error"])           # seeing the hidden feature fixes it
    planted = r["planted"]["quantiles"]
    assert planted["max"] > planted["p50"] > 1.0
    assert all(check["contains_truth"] for check in r["planted"]["checks"])
    assert 1.0 < r["planted"]["needed_gamma"] <= planted["max"]
    assert r["critical_gamma"]["point"] >= 1.0
    lowers = [c["lower"] for c in r["curve"]]
    uppers = [c["upper"] for c in r["curve"]]
    assert lowers == sorted(lowers, reverse=True) and uppers == sorted(uppers)
    assert r["curve"][0]["gamma"] == 1.0 and lowers[-1] < truth < uppers[-1]


def test_without_a_confounder_the_recorded_propensities_are_the_true_ones():
    r = run_sensitivity(config(hidden_reward=0.0, hidden_policy=0.0, n_bootstrap=100))
    assert all(v == pytest.approx(1.0) for v in r["planted"]["quantiles"].values())
    snipw = next(e for e in r["nominal"] if e["key"] == "snipw")
    assert r["oracle"]["value"] == pytest.approx(snipw["value"])
    assert abs(snipw["error"]) < 0.04


def test_the_gamma_result_is_presented_as_a_conservative_bound_not_a_warning():
    r = run_sensitivity(config(n_bootstrap=100))
    g = r["critical_gamma"]
    assert g["reading"] == "conservative_bound"
    headline = r["verdict"]["headline"]
    assert headline.startswith("Conservative bound:") and "survives hidden confounding only up to" in headline
    assert "warn" not in headline.lower() and "could disappear" not in headline
    # A point value that leaves sampling noise out is not a guarantee, and the headline gives both readings.
    assert "guarantee" not in headline
    assert f"Γ = {g['point']:.2f}" in headline and f"{g['conservative']:.2f} once sampling noise is allowed for" in headline
    # The measured behaviour on data with nothing hidden travels with every result. (That those numbers
    # are the reported ones is checked in tests/test_results_consistency.py.)
    from causalguard.engine.sensitivity import NO_CONFOUNDER_CHECK
    assert g["no_confounder_check"] == NO_CONFOUNDER_CHECK
    # Here a confounder is planted and the bound triggers below it: not certified at the planted level.
    assert g["point"] < r["planted"]["quantiles"]["max"]
    assert r["verdict"]["fragile_at_planted_level"] is True and r["verdict"]["certified_at_planted_level"] is False


def test_the_bound_triggers_low_even_when_nothing_is_hidden():
    # This is why it is a bound and not an alarm: with no confounder at all, the lift is still
    # "guaranteed only below" a small Γ, because the lift itself is small.
    runs = []
    for seed in range(6):
        r = run_sensitivity(config(hidden_reward=0.0, hidden_policy=0.0, n_bootstrap=100, seed=500 + seed))
        assert r["planted"]["quantiles"]["max"] == pytest.approx(1.0)
        runs.append(r)
    triggered = [r["critical_gamma"]["point"] for r in runs]
    assert all(t is not None and 1.0 < t < 1.6 for t in triggered)
    # Nothing is planted, so every run clears the planted level (1.0), and none is called an artefact that was caught.
    assert all(r["verdict"]["certified_at_planted_level"] and not r["verdict"]["fragile_at_planted_level"] for r in runs)
    assert all(r["verdict"]["outcome"] in ("real_and_certified", "artefact_and_missed") for r in runs)


def test_the_headline_says_so_when_the_lift_is_inside_sampling_noise():
    # With nothing hidden and a lift too small to tell from zero, the point value of the bound says nothing
    # useful ("only up to 1.01"), and stating it as a result would overclaim.
    found = 0
    for seed in range(10_000, 10_012):
        r = run_sensitivity(config(hidden_reward=0.0, hidden_policy=0.0, n_bootstrap=100, seed=seed))
        snipw = next(e for e in r["nominal"] if e["key"] == "snipw")
        inside = snipw["lift_low"] <= 0 <= snipw["lift_high"]
        g, headline = r["critical_gamma"], r["verdict"]["headline"]
        assert "guarantee" not in headline
        if g["conservative"] is not None and g["conservative"] <= 1.0:
            found += 1
            assert "inside sampling noise even at Γ = 1" in headline and "survives" not in headline, seed
            assert inside, seed
        else:
            assert "survives hidden confounding only up to" in headline, seed
    assert found >= 1


def test_the_no_confounder_note_says_which_scenario_it_describes():
    from causalguard.engine.sensitivity import NO_CONFOUNDER_CHECK

    assert NO_CONFOUNDER_CHECK["scenario"] == "this tool's default scenario"
    assert 0 < NO_CONFOUNDER_CHECK["mean_abs_apparent_lift"] < 0.1
