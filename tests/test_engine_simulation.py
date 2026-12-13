"""The synthetic world: exact truth, reproducibility, and the scenarios the abstract describes."""
import numpy as np
import pytest

from causalguard.engine import params
from causalguard.engine.benchmark import run_benchmark
from causalguard.engine.policies import UniformPolicy, model_policy
from causalguard.engine.simulation import deploy, run_simulation, simulate, stream, world_from_config


def config(kind="simulation", **overrides):
    clean, errors = params.validate(kind, {**params.defaults(kind), **overrides})
    assert not errors, errors
    return clean


def by_key(round_result):
    return {e["key"]: e for e in round_result["estimates"]}


def test_exact_policy_value_matches_a_very_large_deployment():
    cfg = config()
    world = world_from_config(cfg, seed=3)
    policy = model_policy(world, noise=0.5, beta=2.0, epsilon=0.02, rng=stream(3, 12))
    logs = deploy(world, policy, period=0, n=200_000, drift=0.0, rng=stream(3, 31, 0))
    exact = logs.value_of(logs.probs)
    standard_error = logs.reward.std() / np.sqrt(logs.n)
    assert abs(logs.mean_reward - exact) < 4 * standard_error


def test_recorded_propensity_is_the_probability_of_the_logged_action():
    cfg = config()
    world = world_from_config(cfg, seed=4)
    logs = deploy(world, UniformPolicy(cfg["n_actions"]), period=0, n=1000, drift=0.0, rng=stream(4, 31, 0))
    assert np.allclose(logs.logged().pscore, 1.0 / cfg["n_actions"])
    assert np.allclose(logs.probs.sum(axis=1), 1.0)


def test_same_seed_gives_identical_results_and_a_new_seed_does_not():
    a = run_simulation(config(n_rounds=1500, n_bootstrap=100))
    b = run_simulation(config(n_rounds=1500, n_bootstrap=100))
    c = run_simulation(config(n_rounds=1500, n_bootstrap=100, seed=99))
    assert a["rounds"][0]["estimates"] == b["rounds"][0]["estimates"]
    assert a["rounds"][0]["truth"] != c["rounds"][0]["truth"]


def test_drift_makes_before_after_overstate_a_change_that_did_nothing():
    preset = next(p for p in params.SIMULATION_PRESETS if p["id"] == "drift-trap")
    result = run_simulation(config(**preset["values"], n_bootstrap=300))
    r = result["rounds"][0]
    rows = by_key(r)
    assert abs(r["truth"]["lift"]) < 0.02                       # the new policy is no better
    assert rows["naive"]["lift"] > 0.06                          # but before/after reports a clear win
    assert rows["naive"]["covers"] is False
    assert abs(rows["dr"]["error"]) < 0.03 and rows["dr"]["covers"]
    assert r["verdict"]["headline"] == "It just looked like it did."


def test_without_drift_before_after_agrees_with_the_counterfactual():
    preset = next(p for p in params.SIMULATION_PRESETS if p["id"] == "real-win")
    r = run_simulation(config(**preset["values"], n_bootstrap=300))["rounds"][0]
    rows = by_key(r)
    assert r["truth"]["lift"] > 0.005
    assert abs(rows["naive"]["error"]) < 0.03
    assert rows["dr"]["lift"] > 0


def test_poor_overlap_raises_the_flag():
    preset = next(p for p in params.SIMULATION_PRESETS if p["id"] == "poor-overlap")
    r = run_simulation(config(**preset["values"], n_bootstrap=100))["rounds"][0]
    assert r["diagnostics"]["flag"]["level"] == "unreliable"
    assert r["diagnostics"]["ess_ratio"] < 0.05


def test_closed_loop_runs_every_round_and_the_deployed_policy_gets_greedier():
    result = run_simulation(config(mode="closed_loop", n_deployments=4, drift=0.15, n_rounds=2000,
                                   n_bootstrap=100))
    rounds = result["rounds"]
    assert [r["round"] for r in rounds] == [1, 2, 3, 4]
    greed = [r["logging_policy"]["mean_top_probability"] for r in rounds]
    assert greed[-1] > greed[0] + 0.1
    assert rounds[-1]["diagnostics"]["ess_ratio"] < rounds[0]["diagnostics"]["ess_ratio"]
    assert result["summary"]["rounds"] == 4
    assert [e["key"] for e in rounds[0]["estimates"]] == ["naive", "dm", "ipw", "snipw", "dr", "dros"]


def test_refit_as_the_new_policy_reuses_the_next_deployment():
    rounds = simulate(config(mode="closed_loop", n_deployments=3, new_kind="refit", n_rounds=1500,
                             n_bootstrap=100))
    assert len(rounds) == 3
    # The refit policy really was deployed next, so its "after" average is the next round's "before".
    assert rounds[0]["observed"]["after"] == pytest.approx(rounds[1]["observed"]["before"])


def test_ranking_scores_candidate_policies():
    rounds = simulate(config(n_rounds=3000, n_bootstrap=100), rank=True)
    ranking = rounds[0]["ranking"]
    assert ranking["n_candidates"] == 7
    assert ranking["spearman"]["dr"] > 0.8


def test_benchmark_reports_the_evaluation_plan_metrics():
    cfg = config("benchmark", n_seeds=5, n_deployments=2, n_rounds=1500, n_bootstrap=100)
    result = run_benchmark(cfg)
    assert result["n_cells"] == 10
    rows = {e["key"]: e for e in result["estimators"]}
    assert set(rows) == {"naive", "dm", "ipw", "snipw", "dr", "dros"}
    assert rows["naive"]["rmse"] > rows["dr"]["rmse"]
    assert rows["naive"]["spearman"] is None and -1 <= rows["dr"]["spearman"] <= 1
    assert 0 <= rows["dr"]["coverage"] <= 1 and rows["dr"]["mean_width"] > 0
    assert len(rows["dr"]["rmse_by_round"]) == 2
    assert [c["id"] for c in result["claims"]] == ["naive-misleads", "dr-snipw-near-truth", "flag-predicts"]
    assert sum(level["cells"] for level in result["flag_test"]["levels"]) == 10


# ------------------------------------------------------------------------------ stress-test options
def test_stress_options_are_off_by_default_and_do_not_touch_the_truth():
    plain = simulate(config(n_rounds=2000, n_bootstrap=100))[0]
    explicit = simulate(config(n_rounds=2000, n_bootstrap=100, pscore_noise=0.0, reward_model="fitted"))[0]
    assert plain["estimates"] == explicit["estimates"]
    noisy = simulate(config(n_rounds=2000, n_bootstrap=100, pscore_noise=0.5))[0]
    assert noisy["truth"] == plain["truth"]                       # only what the analyst is handed changes
    assert by_key(noisy)["ipw"]["value"] != by_key(plain)["ipw"]["value"]


def test_propensity_noise_inflates_the_weights_as_theory_says():
    # Recorded p = true p * exp(sigma z): weights are multiplied by exp(-sigma z), whose mean is exp(sigma^2 / 2).
    cfg = config(n_rounds=20000, n_bootstrap=100, new_kind="uniform", old_beta=0.0, clip=1000)
    clean = simulate(cfg)[0]["diagnostics"]["mean_weight"]
    noisy = simulate({**cfg, "pscore_noise": 0.5})[0]["diagnostics"]["mean_weight"]
    assert clean == pytest.approx(1.0, abs=1e-9)                  # uniform logging, uniform target: every weight is 1
    assert noisy == pytest.approx(np.exp(0.5 ** 2 / 2), rel=0.02)


def test_constant_reward_model_makes_the_direct_method_the_logged_average():
    r = simulate(config(n_rounds=2000, n_bootstrap=100, reward_model="constant"))[0]
    rows = by_key(r)
    assert rows["dm"]["value"] == pytest.approx(r["observed"]["before"])
    fitted = by_key(simulate(config(n_rounds=2000, n_bootstrap=100))[0])
    assert rows["dr"]["value"] != fitted["dr"]["value"]
    assert rows["ipw"]["value"] == pytest.approx(fitted["ipw"]["value"])       # weighting does not use the model


def test_a_wrong_reward_model_can_be_wrong_in_level_and_in_which_action_it_credits():
    # The plain "constant" model is the logged average: no shape, but the right level. Two study settings make it
    # worse: a constant at a chosen level, and the fitted model with its action columns moved along by one.
    base = dict(n_rounds=3000, n_bootstrap=100)
    fitted = by_key(simulate(config(**base))[0])
    logged = simulate(config(**base, reward_model="constant"))[0]
    half = by_key(simulate({**config(**base, reward_model="constant"), "reward_model_level": 0.5})[0])
    assert by_key(logged)["dm"]["value"] == pytest.approx(logged["observed"]["before"])
    assert half["dm"]["value"] == pytest.approx(0.5)                             # the direct method is the constant
    moved = by_key(simulate({**config(**base), "reward_model_shift": 1})[0])
    assert moved["dm"]["value"] != pytest.approx(fitted["dm"]["value"], abs=1e-6)
    for wrong in (half, moved):
        assert wrong["ipw"]["value"] == pytest.approx(fitted["ipw"]["value"])    # weighting does not use the model
        assert wrong["snipw"]["value"] == pytest.approx(fitted["snipw"]["value"])
    # Off by default: a shift of zero and no level change nothing.
    assert by_key(simulate({**config(**base), "reward_model_shift": 0})[0])["dr"]["value"] == fitted["dr"]["value"]


def test_systematic_propensity_error_misstates_a_decided_policy_but_not_a_uniform_one():
    from causalguard.engine.simulation import recorded_propensities

    cfg = config(n_rounds=3000)
    world = world_from_config(cfg, seed=5)
    uniform = deploy(world, UniformPolicy(cfg["n_actions"]), period=0, n=3000, drift=0.0, rng=stream(5, 31, 0))
    assert np.allclose(recorded_propensities(uniform, {"pscore_power": 0.75}, 5, 0), 1.0 / cfg["n_actions"])
    greedy = deploy(world, model_policy(world, noise=0.2, beta=5.0, epsilon=0.01, rng=stream(5, 12)),
                    period=0, n=3000, drift=0.0, rng=stream(5, 31, 0))
    true_p = greedy.observable_probs[np.arange(3000), greedy.action]
    recorded = recorded_propensities(greedy, {"pscore_power": 0.75}, 5, 0)
    assert np.array_equal(recorded_propensities(greedy, {}, 5, 0), true_p)
    # Flattening the distribution understates the favourite action and overstates the rare ones.
    assert np.all(recorded[true_p > 0.6] < true_p[true_p > 0.6])
    assert np.all(recorded[true_p < 0.05] > true_p[true_p < 0.05])
