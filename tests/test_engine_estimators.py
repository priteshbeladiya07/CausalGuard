"""The estimators, the bootstrap and the overlap gate, checked on problems with known answers."""
import numpy as np
import pytest

from causalguard.engine.bootstrap import bootstrap_estimators, bootstrap_means, percentile_interval
from causalguard.engine.diagnostics import effective_sample_size, overlap_diagnostics
from causalguard.engine.estimators import (SHRINKAGE_GRID, build_terms, point_estimates, shrinkage_weights,
                                           tune_shrinkage)
from causalguard.engine.pipeline import ContractError, LoggedData, evaluate_target
from causalguard.engine.reward_model import AdditiveModel, PerActionModel, cross_fit_predict


def tiny_problem(n, rng, logging=(0.7, 0.2, 0.1), target=(0.1, 0.3, 0.6), reward=(0.2, 0.5, 0.8)):
    """Three context-free actions with known reward rates. Truth is a dot product."""
    logging, target, reward = map(np.asarray, (logging, target, reward))
    action = rng.choice(3, size=n, p=logging)
    r = (rng.random(n) < reward[action]).astype(float)
    data = LoggedData(context=np.zeros((n, 0)), action=action, reward=r, pscore=logging[action], n_actions=3)
    target_probs = np.tile(target, (n, 1))
    return data, target_probs, float(target @ reward), reward


def estimates(data, target_probs, q_hat, clip=None):
    terms, meta = build_terms(reward=data.reward, action=data.action, pscore=data.pscore,
                              target_probs=target_probs, q_hat=q_hat, clip=clip)
    return point_estimates(terms), terms, meta


def test_weighting_estimators_are_unbiased():
    rng = np.random.default_rng(1)
    draws = {"ipw": [], "snipw": [], "dr": []}
    for _ in range(300):
        data, target_probs, truth, _ = tiny_problem(2000, rng)
        wrong_model = np.full((data.n, 3), 0.5)            # DR must survive a useless reward model
        values, _, _ = estimates(data, target_probs, wrong_model)
        for key in draws:
            draws[key].append(values[key])
    for key, values in draws.items():
        standard_error = np.std(values) / np.sqrt(len(values))
        assert abs(np.mean(values) - truth) < 4 * standard_error + 1e-3, key


def test_direct_method_is_exact_with_the_true_reward_function():
    rng = np.random.default_rng(2)
    data, target_probs, truth, reward = tiny_problem(500, rng)
    values, _, _ = estimates(data, target_probs, np.tile(reward, (data.n, 1)))
    assert values["dm"] == pytest.approx(truth)


def test_evaluating_the_logging_policy_returns_the_logged_average():
    rng = np.random.default_rng(3)
    data, _, _, _ = tiny_problem(1000, rng)
    same = np.tile([0.7, 0.2, 0.1], (data.n, 1))
    values, _, meta = estimates(data, same, np.full((data.n, 3), 0.4))
    assert np.allclose(meta["weights"], 1.0)
    assert values["ipw"] == pytest.approx(data.reward.mean())
    assert values["snipw"] == pytest.approx(data.reward.mean())
    assert values["dr"] == pytest.approx(data.reward.mean())


def test_clipping_caps_weights_and_reports_the_threshold():
    rng = np.random.default_rng(4)
    data, target_probs, _, _ = tiny_problem(1000, rng)
    _, terms, meta = estimates(data, target_probs, np.full((data.n, 3), 0.5), clip=2.0)
    assert meta["clip"] == 2.0
    assert terms["ipw"].max() <= 2.0 + 1e-12
    assert meta["weights"].max() > 2.0            # the raw weights are kept for the diagnostics


def test_shrinkage_weights_are_bounded_and_reduce_to_plain_weights():
    w = np.array([0.0, 0.5, 1.0, 10.0, 1000.0])
    assert np.array_equal(shrinkage_weights(w, np.inf), w)
    shrunk = shrinkage_weights(w, 100.0)
    assert shrunk.max() <= np.sqrt(100.0) / 2 + 1e-12
    assert shrunk[2] == pytest.approx(100.0 / 101.0)


def test_slope_returns_a_candidate_from_the_grid():
    rng = np.random.default_rng(5)
    data, target_probs, _, _ = tiny_problem(1500, rng)
    q = np.full((data.n, 3), 0.5)
    w = target_probs[np.arange(data.n), data.action] / data.pscore
    lam, table = tune_shrinkage(data.reward, w, q[np.arange(data.n), data.action], (target_probs * q).sum(1))
    assert lam in SHRINKAGE_GRID
    assert len(table) == len(SHRINKAGE_GRID)


def test_bootstrap_matches_direct_resampling():
    rng = np.random.default_rng(6)
    columns = rng.normal(size=(400, 2))
    replicates = bootstrap_means(columns, 4000, np.random.default_rng(7))
    assert replicates.shape == (4000, 2)
    assert np.allclose(replicates.mean(axis=0), columns.mean(axis=0), atol=0.01)
    assert np.allclose(replicates.std(axis=0), columns.std(axis=0) / np.sqrt(400), rtol=0.08)


def test_bootstrap_interval_covers_the_truth_at_roughly_the_nominal_rate():
    rng = np.random.default_rng(8)
    hits = 0
    trials = 200
    for i in range(trials):
        data, target_probs, truth, reward = tiny_problem(600, rng)
        terms, _ = build_terms(reward=data.reward, action=data.action, pscore=data.pscore,
                               target_probs=target_probs, q_hat=np.tile(reward, (data.n, 1)), clip=None)
        ci = percentile_interval(bootstrap_estimators(terms, 300, np.random.default_rng(i))["dr"], 0.95)
        hits += ci["low"] <= truth <= ci["high"]
    assert 0.88 <= hits / trials <= 0.995


def test_effective_sample_size_extremes():
    assert effective_sample_size(np.ones(500)) == pytest.approx(500)
    one_heavy = np.r_[np.zeros(499), 1.0]
    assert effective_sample_size(one_heavy) == pytest.approx(1.0)


def test_reliability_flag_tracks_overlap():
    rng = np.random.default_rng(9)
    good = overlap_diagnostics(weights=rng.uniform(0.8, 1.2, 5000), pscore=np.full(5000, 0.3), clip=20.0)
    assert good["flag"]["level"] == "reliable"
    weights = np.r_[np.full(4950, 0.02), np.full(50, 99.0)]
    bad = overlap_diagnostics(weights=weights, pscore=np.full(5000, 0.01), clip=20.0)
    assert bad["flag"]["level"] == "unreliable"
    assert bad["clipped_share"] == pytest.approx(0.01)
    assert bad["ess_ratio"] < 0.05
    assert sum(b["share_of_rounds"] for b in bad["histogram"]) == pytest.approx(1.0)


def test_unsupported_mass_is_reported_when_the_logging_distribution_is_known():
    n = 1000
    logging = np.tile([0.9995, 0.0005], (n, 1))
    target = np.tile([0.5, 0.5], (n, 1))
    d = overlap_diagnostics(weights=np.ones(n), pscore=np.full(n, 0.9995), clip=20.0,
                            target_probs=target, logging_probs=logging)
    assert d["unsupported_mass"] == pytest.approx(0.5)
    assert d["flag"]["level"] == "unreliable"


def test_contract_rejects_bad_propensities():
    data = LoggedData(context=np.zeros((3, 1)), action=[0, 1, 0], reward=[1, 0, 1], pscore=[0.5, 0.0, 0.5],
                      n_actions=2)
    with pytest.raises(ContractError):
        data.validate()


def test_reward_models_recover_a_logistic_signal():
    rng = np.random.default_rng(10)
    n = 6000
    x = rng.normal(size=(n, 2))
    action = rng.integers(0, 3, size=n)
    true_logit = np.array([0.5, -0.5, 0.0])[action] + x[:, 0] * np.array([1.0, -1.0, 0.3])[action]
    reward = (rng.random(n) < 1 / (1 + np.exp(-true_logit))).astype(float)
    per_action = PerActionModel(3).fit(x, action, reward).predict_all(x)
    truth = 1 / (1 + np.exp(-(np.array([0.5, -0.5, 0.0])[None, :] + x[:, :1] * np.array([1.0, -1.0, 0.3])[None, :])))
    assert np.abs(per_action - truth).mean() < 0.04
    out_of_fold = cross_fit_predict(lambda: PerActionModel(3), x, action, reward, n_folds=3,
                                    rng=np.random.default_rng(0))
    assert out_of_fold.shape == (n, 3) and np.abs(out_of_fold - truth).mean() < 0.05
    additive = AdditiveModel(3, n_positions=2).fit(x, action, reward, rng.integers(0, 2, size=n))
    assert additive.predict_all(x, np.zeros(n, dtype=int)).shape == (n, 3)


def test_reward_model_survives_actions_with_no_data():
    x = np.random.default_rng(11).normal(size=(50, 2))
    action = np.zeros(50, dtype=int)
    reward = (np.arange(50) % 2).astype(float)
    predictions = PerActionModel(3).fit(x, action, reward).predict_all(x)
    assert np.all(np.isfinite(predictions)) and predictions.shape == (50, 3)


def test_evaluate_target_reports_every_estimator_with_an_interval():
    rng = np.random.default_rng(12)
    data, target_probs, truth, reward = tiny_problem(3000, rng)
    out = evaluate_target(data, target_probs, np.tile(reward, (data.n, 1)), clip=20.0, n_bootstrap=200,
                          ci_level=0.95, rng=np.random.default_rng(0))
    keys = [e["key"] for e in out["estimates"]]
    assert keys == ["dm", "ipw", "snipw", "dr", "dros"]
    tolerance = 1e-9          # the direct method has no spread here, so its interval is a single point
    for row in out["estimates"]:
        assert row["low"] - tolerance <= row["value"] <= row["high"] + tolerance
        assert row["lift_low"] - tolerance <= row["lift"] <= row["lift_high"] + tolerance
    assert out["diagnostics"]["flag"]["level"] in {"reliable", "caution", "unreliable"}


# ------------------------------------------------------------------------------ clipping rule
def test_default_clipping_threshold_is_the_square_root_of_the_log_size():
    from causalguard.engine.estimators import AUTO_CLIP, resolve_clip

    assert resolve_clip(AUTO_CLIP, 5000) == pytest.approx(np.sqrt(5000))
    assert resolve_clip(AUTO_CLIP, 10_000) == pytest.approx(100.0)
    assert resolve_clip(20.0, 5000) == 20.0                 # a positive setting is used as given
    assert resolve_clip(None, 5000) is None                 # None still means no clipping
    rng = np.random.default_rng(13)
    data, target_probs, _, _ = tiny_problem(400, rng, logging=(0.94, 0.05, 0.01), target=(0.1, 0.1, 0.8))
    _, terms, meta = estimates(data, target_probs, np.full((data.n, 3), 0.5), clip=AUTO_CLIP)
    assert meta["clip"] == pytest.approx(20.0)              # sqrt(400)
    assert meta["weights"].max() == pytest.approx(80.0)     # 0.8 / 0.01, kept for the diagnostics
    assert terms["ipw"].max() <= 20.0 + 1e-12


def test_clipping_bias_shrinks_as_the_log_grows_under_the_default_rule():
    # With a fixed cap the clipped IPW keeps the same bias at any sample size.
    # With the square-root rule the cap passes the largest weight once the log is big enough.
    logging, target, reward = (0.94, 0.05, 0.01), (0.1, 0.1, 0.8), (0.2, 0.5, 0.8)
    truth = float(np.dot(target, reward))
    rng = np.random.default_rng(14)

    def mean_ipw(n, clip, repeats=200):
        out = []
        for _ in range(repeats):
            data, target_probs, _, _ = tiny_problem(n, rng, logging=logging, target=target, reward=reward)
            out.append(estimates(data, target_probs, np.full((data.n, 3), 0.5), clip=clip)[0]["ipw"])
        return float(np.mean(out))

    from causalguard.engine.estimators import AUTO_CLIP
    fixed_small, fixed_large = mean_ipw(400, 20.0), mean_ipw(10_000, 20.0, repeats=60)
    auto_small, auto_large = mean_ipw(400, AUTO_CLIP), mean_ipw(10_000, AUTO_CLIP, repeats=60)
    assert fixed_small < truth - 0.3 and fixed_large < truth - 0.3      # the bias does not go away
    assert auto_small < truth - 0.3                                      # sqrt(400) = 20: the same cap
    assert abs(auto_large - truth) < 0.05                                # sqrt(10,000) = 100 > 80: no cap bites


# ------------------------------------------------------------------------------ block bootstrap
def block_problem(sizes=(400, 400, 400, 400, 400), within_sd=0.1, seed=20):
    rng = np.random.default_rng(seed)
    blocks = np.concatenate([np.full(m, g) for g, m in enumerate(sizes)])
    values = np.concatenate([g + within_sd * rng.normal(size=m) for g, m in enumerate(sizes)])
    return blocks, values


def test_block_resampling_counts_respect_each_scheme():
    from causalguard.engine.bootstrap import block_count_chunks

    blocks, _ = block_problem(sizes=(30, 50, 20))
    rng = np.random.default_rng(21)
    within = np.vstack(list(block_count_chunks(blocks, 40, rng, "within_blocks")))
    assert within.shape == (40, 100)
    for g, m in enumerate((30, 50, 20)):
        assert np.all(within[:, blocks == g].sum(axis=1) == m)          # every block keeps its size

    whole = np.vstack(list(block_count_chunks(blocks, 40, rng, "whole_blocks")))
    for g in range(3):
        block = whole[:, blocks == g]
        assert np.all(block == block[:, :1])                             # a block is taken or left as one piece
    assert np.all(whole[:, [0, 30, 80]].sum(axis=1) == 3)                # three block draws per replicate

    two = np.vstack(list(block_count_chunks(blocks, 40, rng, "two_stage")))
    for g, m in enumerate((30, 50, 20)):
        assert np.all(two[:, blocks == g].sum(axis=1) % m == 0)          # whole draws of the block, rows reshuffled
    assert not np.all(two[:, blocks == 0] == two[:, [0]])                # and rows inside do vary
    assert np.all(two.sum(axis=1) > 0)

    with pytest.raises(ValueError):
        list(block_count_chunks(blocks, 5, rng, "sideways"))


def test_block_schemes_measure_different_things():
    blocks, values = block_problem()
    columns = values[:, None]
    spread = {scheme: bootstrap_means(columns, 2000, np.random.default_rng(22), blocks=blocks, scheme=scheme).std()
              for scheme in ("rows", "within_blocks", "whole_blocks", "two_stage")}
    n = len(values)
    assert spread["within_blocks"] == pytest.approx(0.1 / np.sqrt(n), rel=0.15)          # noise inside blocks only
    assert spread["rows"] == pytest.approx(values.std() / np.sqrt(n), rel=0.1)           # adds the gaps between blocks
    assert spread["whole_blocks"] == pytest.approx(np.sqrt(2.0 / 5.0), rel=0.1)          # blocks as the sample
    assert spread["two_stage"] >= spread["whole_blocks"] * 0.9
    assert spread["within_blocks"] < spread["rows"] < spread["whole_blocks"]


def test_rows_scheme_with_blocks_is_the_plain_bootstrap():
    blocks, values = block_problem()
    plain = bootstrap_means(values[:, None], 200, np.random.default_rng(23))
    labelled = bootstrap_means(values[:, None], 200, np.random.default_rng(23), blocks=blocks, scheme="rows")
    assert np.array_equal(plain, labelled)


def test_a_block_scheme_without_blocks_is_refused_not_quietly_ignored():
    from causalguard.engine.bootstrap import bootstrap_means

    columns = np.arange(12, dtype=float).reshape(6, 2)
    for scheme in ("within_blocks", "whole_blocks", "two_stage"):
        with pytest.raises(ValueError, match="blocks"):
            bootstrap_means(columns, 20, np.random.default_rng(0), scheme=scheme)
    with pytest.raises(ValueError, match="scheme"):
        bootstrap_means(columns, 20, np.random.default_rng(0), blocks=np.array([0, 0, 0, 1, 1, 1]), scheme="by_week")
    assert bootstrap_means(columns, 20, np.random.default_rng(0)).shape == (20, 2)          # the plain bootstrap


def test_whole_block_replicates_are_weighted_means_when_blocks_differ_in_size():
    blocks, values = block_problem(sizes=(10, 1000), within_sd=0.0)
    replicates = bootstrap_means(values[:, None], 400, np.random.default_rng(24), blocks=blocks, scheme="whole_blocks")
    # Two blocks with means 0 and 1: a replicate is all-0, all-1, or their size-weighted mix.
    expected = {0.0, 1.0, 1000 / 1010}
    assert all(any(abs(r - e) < 1e-9 for e in expected) for r in replicates[:, 0])


def test_pooled_estimate_stacks_rounds_and_keeps_them_as_blocks():
    from causalguard.engine.pipeline import pooled_estimate

    rng = np.random.default_rng(25)
    rounds, truths = [], []
    for shift in (0.0, 0.1, 0.2):
        reward = (0.2 + shift, 0.5, 0.8)
        data, target_probs, truth, _ = tiny_problem(1500, rng, reward=reward)
        terms, _ = build_terms(reward=data.reward, action=data.action, pscore=data.pscore,
                               target_probs=target_probs, q_hat=np.tile(reward, (data.n, 1)), clip=None)
        rounds.append(terms)
        truths.append(truth)
    pooled = pooled_estimate(rounds, n_bootstrap=400, ci_level=0.95, rng=np.random.default_rng(26))
    rows = {e["key"]: e for e in pooled["estimates"]}
    assert pooled["n"] == 4500 and pooled["n_blocks"] == 3 and pooled["scheme"] == "within_blocks"
    assert rows["dr"]["value"] == pytest.approx(np.mean([t["dr"].mean() for t in rounds]))
    assert rows["dr"]["low"] <= np.mean(truths) <= rows["dr"]["high"]
    wide = pooled_estimate(rounds, n_bootstrap=400, ci_level=0.95, rng=np.random.default_rng(26), scheme="whole_blocks")
    wide_dr = next(e for e in wide["estimates"] if e["key"] == "dr")
    assert wide_dr["high"] - wide_dr["low"] > rows["dr"]["high"] - rows["dr"]["low"]


# ------------------------------------------------------------------------------ the calibrated flag
def flag_for(n, effective, reward_rate=0.7, clip=None, with_reward=True):
    """Weights with a chosen effective sample size (m rounds of equal weight, the rest zero) and reward rate."""
    m = int(round(effective))
    w = np.r_[np.full(m, n / m), np.zeros(n - m)]
    reward = (np.arange(n) % 1000 < reward_rate * 1000).astype(float) if with_reward else None
    return overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=clip, reward=reward)


def test_predicted_relative_standard_error_is_spread_over_mean_over_root_effective_rounds():
    from causalguard.engine.diagnostics import predicted_relative_se

    coin = np.r_[np.ones(500), np.zeros(500)]                     # sd = mean = 0.5
    assert predicted_relative_se(400.0, coin) == pytest.approx(1 / 20)
    rare = np.r_[np.ones(4), np.zeros(996)]                       # a 0.4% click rate
    assert predicted_relative_se(400.0, rare) == pytest.approx(np.sqrt(0.996 / 0.004) / 20)
    assert predicted_relative_se(400.0, None) is None
    assert predicted_relative_se(400.0, np.zeros(10)) is None     # no reward at all: nothing to be relative to
    assert predicted_relative_se(0.0, coin) is None


def test_flag_levels_follow_the_two_predicted_standard_errors():
    # That these two are what results/calibration.json chose is checked in tests/test_results_consistency.py.
    from causalguard.engine.diagnostics import RELATIVE_SE_IPW_CAUTION, RELATIVE_SE_UNRELIABLE

    assert (RELATIVE_SE_IPW_CAUTION, RELATIVE_SE_UNRELIABLE) == (0.05, 0.0425)
    n = 5_000
    seen = set()
    for effective in (150, 230, 245, 400, 520, 540, 700, 5000):
        d = flag_for(n, effective)
        # With 70% of rounds rewarded, one standard error of SNIPW and DR is 0.655 / sqrt(effective rounds) of the
        # value. IPW's also carries the spread of the weights: 1 / effective rounds - 1 / rounds more, in squares.
        snipw_dr = np.sqrt(0.3 / 0.7) / np.sqrt(effective)
        ipw = np.sqrt(snipw_dr ** 2 + 1 / effective - 1 / n)
        assert d["predicted_relative_se"] == pytest.approx(snipw_dr, rel=1e-6)
        assert d["predicted_relative_se_ipw"] == pytest.approx(ipw, rel=1e-6)
        level = "unreliable" if snipw_dr > 0.0425 else "caution" if ipw > 0.05 else "reliable"
        assert d["flag"]["level"] == level, effective
        seen.add((effective, level))
    # Where the arithmetic puts the lines at 5,000 rounds: unreliable under 238 effective rounds, caution under 530.
    assert {(230, "unreliable"), (245, "caution"), (520, "caution"), (540, "reliable")} <= seen


def test_ipw_standard_error_is_the_other_one_plus_the_spread_of_the_weights():
    from causalguard.engine.diagnostics import predicted_relative_se, predicted_relative_se_ipw

    reward = np.r_[np.ones(800), np.zeros(200)]                                  # four rounds in five rewarded
    base = predicted_relative_se(500.0, reward)
    assert predicted_relative_se_ipw(500.0, 5000, reward) == pytest.approx(np.sqrt(base ** 2 + 1 / 500 - 1 / 5000))
    assert predicted_relative_se_ipw(500.0, 5000, reward) / base == pytest.approx(2.14, abs=0.01)   # a little over twice
    # Equal weights have no spread: the two are then the same number.
    assert predicted_relative_se_ipw(5000.0, 5000, reward) == pytest.approx(predicted_relative_se(5000.0, reward))
    assert predicted_relative_se_ipw(500.0, 5000, None) is None and predicted_relative_se_ipw(500.0, 5000, np.zeros(9)) is None
    # Against a simulation with weights unrelated to rewards.
    rng = np.random.default_rng(0)
    n, estimates, predicted = 4000, [], []
    for _ in range(1500):
        w = rng.lognormal(0, 1.0, n) / np.exp(0.5)                               # mean 1
        r = (rng.random(n) < 0.8).astype(float)
        estimates.append(np.mean(w * r))
        predicted.append(predicted_relative_se_ipw(effective_sample_size(w), n, r))
    assert np.std(estimates) / 0.8 == pytest.approx(np.sqrt(np.mean(np.square(predicted))), rel=0.08)


def test_flag_means_the_same_for_a_small_log_and_a_large_one():
    # The same 2% share of the log is plenty in a large log and hopeless in a small one.
    large, small = flag_for(50_000, 1000), flag_for(5_000, 100)
    assert large["ess_ratio"] == pytest.approx(0.02) and small["ess_ratio"] == pytest.approx(0.02)
    assert large["flag"]["level"] == "reliable" and small["flag"]["level"] == "unreliable"
    # And a third of a small log is still too few rounds to be sure of.
    third = flag_for(900, 300)
    assert third["ess_ratio"] == pytest.approx(1 / 3) and third["flag"]["level"] == "caution"


def test_flag_asks_for_more_rounds_when_the_reward_is_rare():
    # 2,600 effective rounds: ample when most rounds are rewarded, nowhere near enough for a 0.4% click rate.
    common, rare = flag_for(10_000, 2600, reward_rate=0.7), flag_for(10_000, 2600, reward_rate=0.004)
    assert common["flag"]["level"] == "reliable"
    assert rare["flag"]["level"] == "unreliable" and rare["predicted_relative_se"] > 0.25
    assert "standard error" in rare["flag"]["reasons"][0]


def test_flag_falls_back_to_effective_rounds_when_rewards_are_not_given():
    for effective, level in ((300, "unreliable"), (500, "caution"), (800, "reliable")):
        d = flag_for(5_000, effective, with_reward=False)
        assert d["predicted_relative_se"] is None and d["flag"]["level"] == level, effective


def test_clipped_share_is_reported_but_does_not_move_the_flag_under_the_automatic_cap():
    # Twenty rounds carry a weight of 500, above the automatic cap of 447 (the square root of 200,000 rounds),
    # yet thousands of effective rounds remain. This is the regime the flag was calibrated in.
    n = 200_000
    w = np.r_[np.full(20, 500.0), np.full(n - 20, (n - 20 * 500.0) / (n - 20))]
    reward = (np.arange(n) % 10 < 7).astype(float)
    d = overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=float(np.sqrt(n)), reward=reward)
    assert d["clipped_share"] == pytest.approx(0.0001) and d["ess"] > 5000
    assert d["flag"]["level"] == "reliable"
    assert "clipped" in d["flag"]["reasons"][0]                      # still said out loud beside the flag
    looser = overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=480.0, reward=reward)
    assert looser["clipped_share"] > 0 and looser["flag"]["level"] == "reliable"     # a looser cap: the same


def test_a_cap_set_tighter_than_the_automatic_one_brings_the_original_rule_back():
    # The calibration never saw a tight cap. One that cuts off a real share of the weights biases IPW and DR by
    # about what it cuts, and the uploaded code's rule on the share of capped weights applies there again.
    from causalguard.engine.diagnostics import TIGHT_CAP_CLIPPED_CAUTION, TIGHT_CAP_CLIPPED_UNRELIABLE

    assert (TIGHT_CAP_CLIPPED_CAUTION, TIGHT_CAP_CLIPPED_UNRELIABLE) == (0.001, 0.01)      # the uploaded code's values
    n = 20_000
    reward = (np.arange(n) % 10 < 7).astype(float)

    def with_share_above(k, cap):
        w = np.r_[np.full(k, 30.0), np.full(n - k, (n - k * 30.0) / (n - k))]
        return overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=cap, reward=reward)

    assert with_share_above(400, 20.0)["flag"]["level"] == "unreliable"           # 2% of weights above a cap of 20
    assert with_share_above(40, 20.0)["flag"]["level"] == "caution"               # 0.2%
    assert with_share_above(10, 20.0)["flag"]["level"] == "reliable"              # 0.05%: under both lines
    reason = " ".join(with_share_above(400, 20.0)["flag"]["reasons"])
    assert "tighter than the automatic" in reason and "2.0% of weights" in reason
    # The same weights under the automatic cap, or no cap, are judged by the calibrated scores alone.
    assert with_share_above(400, float(np.sqrt(n)))["flag"]["level"] == "reliable"
    assert with_share_above(400, None)["flag"]["level"] == "reliable"
    # A cap of 1 on an ordinary log: a third of the weights cut, as in the lab.
    rng = np.random.default_rng(3)
    w = rng.lognormal(0, 0.8, 5000)
    w /= w.mean()
    d = overlap_diagnostics(weights=w, pscore=np.full(5000, 0.2), clip=1.0, reward=(rng.random(5000) < 0.7).astype(float))
    assert d["clipped_share"] > 0.3 and d["flag"]["level"] == "unreliable"


def test_flag_is_never_reliable_below_one_hundred_effective_rounds():
    # When nearly every round is rewarded the predicted standard error is tiny however few rounds carry the
    # weight, and IPW (which does not divide by the weight total) is then as bad as the weights are.
    from causalguard.engine.diagnostics import ESS_ABSOLUTE_UNRELIABLE

    assert ESS_ABSOLUTE_UNRELIABLE == 100.0                           # the floor the original flag had
    for effective in (20, 50, 99):
        d = flag_for(10_000, effective, reward_rate=0.99)
        assert d["predicted_relative_se"] < 0.0425, effective         # by SNIPW's and DR's score this is not unreliable
        assert d["flag"]["level"] == "unreliable", effective
        assert "fewer than 100" in " ".join(d["flag"]["reasons"]), effective
    constant = overlap_diagnostics(weights=np.r_[np.full(5, 2000.0), np.zeros(9_995)], pscore=np.full(10_000, 0.2),
                                   clip=None, reward=np.ones(10_000))
    assert constant["predicted_relative_se"] == 0.0 and constant["flag"]["level"] == "unreliable"
    # At and above the floor the calibrated scores decide. A hundred effective rounds is still caution for IPW
    # whatever the rewards are: the weights alone put its standard error near 10% of the value.
    assert flag_for(10_000, 100, reward_rate=0.99)["flag"]["level"] == "caution"
    assert flag_for(10_000, 5_000, reward_rate=0.99)["flag"]["level"] == "reliable"
    assert flag_for(10_000, 100, reward_rate=0.7)["flag"]["level"] == "unreliable"
    assert flag_for(10_000, 99, with_reward=False)["flag"]["level"] == "unreliable"


def test_flag_is_unreliable_when_no_logged_round_has_a_reward():
    # One click in 10,000 rounds reads unreliable. No click at all tells even less, not more.
    n = 10_000
    w = np.r_[np.full(5000, 2.0), np.zeros(5000)]
    one = overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=None, reward=np.r_[1.0, np.zeros(n - 1)])
    none = overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=None, reward=np.zeros(n))
    assert one["flag"]["level"] == "unreliable"
    assert none["predicted_relative_se"] is None and none["flag"]["level"] == "unreliable"
    assert "no logged round has a reward" in none["flag"]["reasons"][0]
    # Rewards that were never handed over are a different matter: then the weights alone decide.
    assert overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=None)["flag"]["level"] == "reliable"


def test_predicted_standard_error_is_a_share_of_the_size_of_the_value():
    from causalguard.engine.diagnostics import predicted_relative_se

    gain = np.r_[np.ones(700), np.zeros(300)]
    assert predicted_relative_se(400.0, -gain) == pytest.approx(predicted_relative_se(400.0, gain))     # a cost
    assert predicted_relative_se(400.0, np.r_[np.ones(5), -np.ones(5)]) is None      # averages exactly zero
    # A log of costs is judged like a log of gains, not by the fallback for missing rewards.
    n = 10_000
    w = np.r_[np.full(5000, 2.0), np.zeros(5000)]
    costs = overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=None, reward=-np.r_[1.0, np.zeros(n - 1)])
    assert costs["flag"]["level"] == "unreliable" and costs["predicted_relative_se"] > 1


def test_flag_says_whose_standard_error_it_predicts():
    # The score is the standard error of the self-normalised estimators. IPW's is larger.
    for effective, level in ((150, "unreliable"), (400, "caution"), (3000, "reliable")):
        d = flag_for(5_000, effective)
        assert d["flag"]["level"] == level and "SNIPW and DR" in d["flag"]["reasons"][0], effective
        assert ("IPW is about" in d["flag"]["reasons"][0]) == (level != "unreliable"), effective
    # Caution is about IPW: its own standard error is past 5% of the value while SNIPW's and DR's is not past 4.25%.
    caution = flag_for(5_000, 400)
    assert caution["predicted_relative_se_ipw"] > 0.05 > 0.0425 > caution["predicted_relative_se"]
    # A flag worked out again from diagnostics saved before IPW's own number was stored gives the same level.
    from causalguard.engine.diagnostics import reliability_flag
    saved = {k: v for k, v in caution.items() if k not in ("flag", "predicted_relative_se_ipw")}
    assert reliability_flag(saved)["level"] == "caution"


def test_a_tiny_clipped_share_is_not_printed_as_zero():
    n = 2_000_000
    w = np.ones(n)
    w[0] = 5000.0
    d = overlap_diagnostics(weights=w, pscore=np.full(n, 0.2), clip=float(np.sqrt(n)),
                            reward=(np.arange(n) % 10 < 7).astype(float))
    assert 0 < d["clipped_share"] < 0.00005 and d["flag"]["level"] == "reliable"
    assert "0.00%" not in d["flag"]["reasons"][0] and "fewer than 0.01% of weights are clipped" in d["flag"]["reasons"][0]


def test_effective_sample_size_survives_weights_too_large_to_square():
    # One recorded propensity of 1e-200 gives a weight whose square is past what a float can hold.
    n = 1000
    w = np.ones(n)
    w[0] = 1e200
    assert effective_sample_size(w) == pytest.approx(1.0)
    d = overlap_diagnostics(weights=w, pscore=np.r_[1e-200, np.full(n - 1, 0.2)], clip=None,
                            reward=(np.arange(n) % 10 < 7).astype(float))
    assert np.isfinite(d["ess"]) and d["ess"] == pytest.approx(1.0)
    assert d["flag"]["level"] == "unreliable"
    assert effective_sample_size(np.zeros(5)) == 0.0 and effective_sample_size(np.array([3.0, 3.0])) == pytest.approx(2.0)


def test_flag_is_unreliable_when_the_weights_cannot_be_summarised():
    from causalguard.engine.diagnostics import reliability_flag

    for bad in (float("nan"), float("inf")):
        d = {"n": 1000, "ess": bad, "ess_ratio": bad, "predicted_relative_se": bad, "mean_weight": 1.0,
             "mean_weight_se": 0.01, "clipped_share": 0.0, "unsupported_mass": 0.0}
        assert reliability_flag(d)["level"] == "unreliable", bad


def test_clip_setting_accepts_only_what_it_documents():
    from causalguard.engine.estimators import AUTO_CLIP, resolve_clip

    assert resolve_clip(None, 400) is None                          # no clipping
    assert resolve_clip(AUTO_CLIP, 400) == 20.0                     # 0: the square root of the number of rounds
    assert resolve_clip(1, 400) == 1.0 and resolve_clip(35.5, 400) == 35.5
    for bad in (-1.0, -0.0001, 0.5, float("nan"), float("inf")):    # a cap under 1 would shrink ordinary weights
        with pytest.raises(ValueError):
            resolve_clip(bad, 400)
