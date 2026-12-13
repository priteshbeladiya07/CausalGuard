"""The validation script's own arithmetic: what counts as a failure, how rules are chosen and scored.

The long runs behind RESULTS.md are not repeated here. These tests feed the script's summary
functions small hand-made evaluations whose right answers are known.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def rv():
    spec = importlib.util.spec_from_file_location("run_validation", ROOT / "scripts" / "run_validation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_cell(seed=1, round_=1, truth=0.7, n=5000, ess=1000.0, clipped=0.0, rse=0.02, flag="reliable", se=None,
              logged_mean=None, rse_ipw="same", **estimates):
    """One evaluated round. ``estimates`` maps an estimator to (value, low, high); the rest sit on the truth.
    ``se`` maps an estimator to its bootstrap standard error; the rest get 0.005."""
    est = {k: [truth, truth - 0.01, truth + 0.01] for k in ("naive", "dm", "ipw", "snipw", "dr", "dros")}
    est.update({k: list(v) for k, v in estimates.items()})
    return {"seed": seed, "round": round_, "n": n, "truth": truth, "true_lift": 0.0, "ess": ess, "ess_ratio": ess / n,
            "clipped_share": clipped, "clip": 70.7, "rse": rse, "rse_ipw": rse if rse_ipw == "same" else rse_ipw,
            "logged_mean": truth if logged_mean is None else logged_mean,
            "tail": 0.1, "mean_weight": 1.0,
            "mean_weight_se": 0.01, "max_weight": 10.0, "unsupported": 0.0, "flag": flag, "est": est,
            "se": {**{k: 0.005 for k in est}, **(se or {})},
            "lift": {k: [0.0, -0.01, 0.01] for k in est},
            "spearman": {k: 1.0 for k in ("dm", "ipw", "snipw", "dr", "dros")},
            "picks": {k: True for k in ("dm", "ipw", "snipw", "dr", "dros")}}


def test_seed_sets_do_not_overlap(rv):
    import itertools

    sets = {name: set(rv.seeds(getattr(rv, name))) for name in (
        "OLD_SEEDS", "CALIBRATION_SEEDS", "REPORTING_SEEDS", "TRANSFER_SEEDS", "SEEN_FLAG_SEEDS", "TRIAL_FLAG_SEEDS")}
    assert set(rv.seeds(rv.FLAG_CALIBRATION_SEEDS)) <= sets["CALIBRATION_SEEDS"]     # the flag is calibrated on calibration seeds
    for a, b in itertools.combinations(sets, 2):
        assert not (sets[a] & sets[b]), (a, b)
    assert not (sets["TRANSFER_SEEDS"] & set(range(40_000, 40_006)))                 # a trial of the final code ran on these six
    assert rv.TRANSFER_SEEDS == (50_000, 100) and rv.SEEN_FLAG_SEEDS == (30_000, 100)
    reporting, calibration = sets["REPORTING_SEEDS"], sets["CALIBRATION_SEEDS"]
    assert len(reporting) >= 100 and len(calibration) >= 100


def test_failure_means_more_than_five_percent_off_the_truth(rv):
    cells = [
        make_cell(ipw=(0.7 * 1.051, 0.6, 0.8)),               # IPW just over the line
        make_cell(ipw=(0.7 * 1.049, 0.6, 0.8)),               # and just under it
        make_cell(dr=(0.7 * 0.94, 0.6, 0.8)),                 # DR misses low
        make_cell(dm=(0.9, 0.89, 0.91), dros=(0.9, 0.89, 0.91)),   # only the two that do not count
    ]
    fail = rv.failures(cells)
    assert fail["ipw"].tolist() == [True, False, False, False]
    assert fail["dr"].tolist() == [False, False, True, False]
    assert fail["any"].tolist() == [True, False, True, False]            # IPW, SNIPW or DR
    assert fail["robust"].tolist() == [False, False, True, False]        # SNIPW or DR only
    assert fail["dm"].tolist() == [False, False, False, True]


def test_old_flag_reproduces_the_earlier_thresholds(rv):
    base = dict(ess=2000.0, ess_ratio=0.4, clipped_share=0.0, tail=0.1, mean_weight=1.0, mean_weight_se=0.01)
    assert rv.old_flag_level(base) == "reliable"
    assert rv.old_flag_level({**base, "ess_ratio": 0.15}) == "caution"          # under 20% of the log
    assert rv.old_flag_level({**base, "ess_ratio": 0.04}) == "unreliable"       # under 5%
    assert rv.old_flag_level({**base, "ess": 90.0}) == "unreliable"             # under 100 rounds
    assert rv.old_flag_level({**base, "clipped_share": 0.002}) == "caution"     # over 0.1% clipped
    assert rv.old_flag_level({**base, "clipped_share": 0.02}) == "unreliable"   # over 1%
    assert rv.old_flag_level({**base, "tail": 0.35}) == "caution"
    assert rv.old_flag_level({**base, "mean_weight": 1.5, "mean_weight_se": 0.01}) == "unreliable"
    assert rv.old_flag_level({**base, "mean_weight": 1.5, "mean_weight_se": 0.5}) == "reliable"   # inside its noise
    # The original also asked how much of the new policy's choices the log never took.
    assert rv.old_flag_level({**base, "unsupported": 0.0}) == "reliable"
    assert rv.old_flag_level({**base, "unsupported": 0.02}) == "caution"         # over 1%
    assert rv.old_flag_level({**base, "unsupported": 0.06}) == "unreliable"      # over 5%
    assert rv.old_flag_level({**base, "unsupported": None}) == "reliable"        # not known for this log


def test_rule_choice_recovers_a_planted_threshold_and_stays_simple(rv):
    rng = np.random.default_rng(0)
    cells = []
    for i in range(600):
        rse = float(rng.uniform(0.005, 0.10))
        fails = rse > 0.04                                     # failure is decided by this score alone
        value = 0.7 * (1.2 if fails else 1.0)
        cells.append(make_cell(seed=i, rse=rse, ess=float(rng.uniform(100, 3000)), clipped=float(rng.uniform(0, 0.004)),
                               snipw=(value, 0.6, 0.8)))
    picked = rv.choose_rule(cells, rv.failures(cells)["robust"])
    assert picked["chosen"] == "predicted relative standard error"       # one threshold: nothing else adds anything
    assert picked["rule"]["primary"]["threshold"] == pytest.approx(0.04, abs=0.0026)
    assert picked["rule"]["secondary"] is None
    flagged = rv.apply_rule(picked["rule"], rv.flag_inputs(cells))
    assert np.mean(flagged == rv.failures(cells)["robust"]) > 0.97


def test_rule_choice_adds_a_second_threshold_only_when_it_earns_it(rv):
    rng = np.random.default_rng(1)
    cells = []
    for i in range(800):
        rse, clipped = float(rng.uniform(0.005, 0.10)), float(rng.uniform(0, 0.004))
        fails = (rse > 0.06) or (clipped > 0.003)              # two separate causes
        cells.append(make_cell(seed=i, rse=rse, clipped=clipped, ess=1000.0, dr=(0.7 * (1.2 if fails else 1.0), 0.6, 0.8)))
    picked = rv.choose_rule(cells, rv.failures(cells)["robust"])
    assert picked["chosen"] == "predicted relative standard error + clipped share"
    assert picked["rule"]["primary"]["threshold"] == pytest.approx(0.06, abs=0.0026)
    assert picked["rule"]["secondary"]["threshold"] == pytest.approx(0.003, abs=0.00021)


def test_flag_metrics_score_the_shipped_levels(rv):
    cells = (
        [make_cell(seed=i, flag="reliable") for i in range(6)] +                                   # 6 passes, unflagged
        [make_cell(seed=10 + i, flag="reliable", ipw=(0.9, 0.8, 1.0)) for i in range(2)] +         # 2 IPW misses, unflagged
        [make_cell(seed=20 + i, flag="caution", ipw=(0.9, 0.8, 1.0)) for i in range(3)] +          # 3 IPW misses, flagged
        [make_cell(seed=30 + i, flag="caution") for i in range(1)] +                               # 1 pass, flagged
        [make_cell(seed=40 + i, flag="unreliable", dr=(0.9, 0.8, 1.0)) for i in range(2)] +        # 2 DR misses, red
        [make_cell(seed=50 + i, flag="unreliable") for i in range(2)]                              # 2 passes, red
    )
    m = rv.flag_metrics(cells)
    assert m["levels"] == {"reliable": 8, "caution": 4, "unreliable": 4}
    c = m["flagged_vs_any"]                                    # flagged = caution or unreliable; target = any fails
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (5, 3, 2, 6)
    assert c["precision"] == pytest.approx(5 / 8) and c["recall"] == pytest.approx(5 / 7)
    assert c["flagged_share"] == pytest.approx(0.5) and c["failure_rate_unflagged"] == pytest.approx(2 / 8)
    u = m["unreliable_vs_robust"]                              # red only; target = SNIPW or DR fails
    assert (u["tp"], u["fp"], u["fn"], u["tn"]) == (2, 2, 0, 12)
    assert m["by_level"]["caution"]["any"]["k"] == 3 and m["by_level"]["caution"]["robust"]["k"] == 0


def test_estimator_summary_counts_coverage_and_growth(rv):
    cells = []
    for seed in range(30):
        for round_ in (1, 2, 3):
            error = 0.01 * round_ * (1 if seed % 2 else -1)   # the error doubles and triples with the round
            covers = seed < 24                                 # 24 of 30 seeds: the interval holds the truth
            low, high = (0.7 - 0.05, 0.7 + 0.05) if covers else (0.9, 1.0)
            cells.append(make_cell(seed=seed, round_=round_, dr=(0.7 + error, low, high)))
    out = rv.estimator_summary(cells, "dr", np.random.default_rng(0))
    assert out["coverage"]["k"] == 72 and out["coverage"]["n"] == 90 and out["coverage"]["rate"] == pytest.approx(0.8)
    assert [r["round"] for r in out["by_round"]] == [1, 2, 3]
    assert [r["rmse"]["value"] for r in out["by_round"]] == pytest.approx([0.01, 0.02, 0.03])
    assert out["rmse_growth_last_over_first"]["value"] == pytest.approx(3.0)
    assert out["relative_error_slope_per_round"]["value"] == pytest.approx(0.01 / 0.7)
    assert out["rmse"]["value"] == pytest.approx(np.sqrt(np.mean([0.01 ** 2, 0.02 ** 2, 0.03 ** 2])))
    assert out["failure"]["rate"] == 0.0                       # the largest miss is 0.03 of 0.7: 4.3%
    assert out["picks_best_policy"]["rate"] == 1.0 and out["spearman"]["value"] == pytest.approx(1.0)


def test_thinning_a_curve_keeps_its_ends(rv):
    points = [{"recall": i / 999, "precision": 1 - i / 2000} for i in range(1000)]
    thinned = rv.thin(points, keep=50)
    assert len(thinned) <= 50 and thinned[0] == points[0] and thinned[-1] == points[-1]
    assert rv.thin(points[:20], keep=50) == points[:20]


def test_flag_metrics_say_what_the_uncalibrated_floors_moved(rv):
    cells = (
        [make_cell(seed=i, rse=0.01, rse_ipw=0.03, flag="reliable") for i in range(5)] +        # scores and flag agree
        [make_cell(seed=10 + i, rse=0.03, rse_ipw=0.06, flag="caution") for i in range(3)] +    # IPW's score past 5%
        [make_cell(seed=20 + i, rse=0.06, rse_ipw=0.09, flag="unreliable") for i in range(2)] +
        [make_cell(seed=30, rse=0.01, rse_ipw=0.03, ess=60.0, flag="unreliable")] +             # the 100-round floor
        [make_cell(seed=31, rse=0.03, rse_ipw=0.11, ess=90.0, flag="unreliable")] +
        [make_cell(seed=32, rse=0.01, rse_ipw=0.03, flag="caution")]                            # the mean-weight floor
    )
    m = rv.flag_metrics(cells)
    assert m["levels"] == {"reliable": 5, "caution": 4, "unreliable": 4}
    assert m["levels_by_score_alone"] == {"reliable": 7, "caution": 4, "unreliable": 2}
    moved = {k: v for k, v in m["moved_by_floors"].items() if v}
    assert moved == {"reliable to caution": 1, "reliable to unreliable": 1, "caution to unreliable": 1}
    assert m["flagged_by_floors_alone"] == 2
    old = rv.flag_metrics(cells, shipped=False)                 # cells labelled by an earlier flag: no such comparison
    assert "moved_by_floors" not in old and "levels_by_score_alone" not in old
    # Caution reads IPW's score, unreliable reads SNIPW's and DR's.
    assert rv.score_only_level(make_cell(rse=0.03, rse_ipw=0.049)) == "reliable"
    assert rv.score_only_level(make_cell(rse=0.03, rse_ipw=0.051)) == "caution"
    assert rv.score_only_level(make_cell(rse=0.043, rse_ipw=0.051)) == "unreliable"
    assert rv.score_only_level(make_cell(rse=None, rse_ipw=None, ess=300.0)) == "unreliable"       # no reward given: by rounds
    assert rv.score_only_level(make_cell(rse=None, rse_ipw=None, ess=500.0)) == "caution"
    assert rv.score_only_level(make_cell(rse=None, rse_ipw=None, ess=800.0)) == "reliable"


def test_flag_metrics_compare_each_estimators_own_standard_error_with_the_score(rv):
    # The score is 2% of the value. IPW's own standard error is 4% of its value here, SNIPW's 2%, DR's 1.8%.
    cells = [make_cell(seed=i, truth=0.75, rse=0.02, se={"ipw": 0.04 * 0.75, "snipw": 0.02 * 0.75, "dr": 0.018 * 0.75})
             for i in range(10)]
    ratio = rv.flag_metrics(cells)["bootstrap_se_over_predicted"]
    assert ratio["ipw"]["median"] == pytest.approx(2.0) and ratio["ipw"]["n"] == 10
    assert ratio["snipw"]["median"] == pytest.approx(1.0) and ratio["dr"]["median"] == pytest.approx(0.9)
    # With three rounds in four rewarded, IPW's standard error should be about sqrt(1 / (1 - 0.75)) = 2 scores.
    assert rv.flag_metrics(cells)["ipw_factor_expected"] == pytest.approx(2.0)
    rare = [make_cell(seed=i, truth=0.2, rse=0.02) for i in range(10)]
    assert rv.flag_metrics(rare)["ipw_factor_expected"] == pytest.approx(np.sqrt(1 / 0.8))


def test_flag_metrics_say_who_fails_when_the_flag_is_green(rv):
    cells = (
        [make_cell(seed=i, flag="reliable") for i in range(6)] +
        [make_cell(seed=10 + i, flag="reliable", ipw=(0.9, 0.8, 1.0)) for i in range(3)] +             # IPW alone
        [make_cell(seed=20, flag="reliable", ipw=(0.9, 0.8, 1.0), dr=(0.9, 0.8, 1.0))] +               # IPW and DR
        [make_cell(seed=21, flag="reliable", snipw=(0.9, 0.8, 1.0))] +                                 # SNIPW alone
        [make_cell(seed=30 + i, flag="caution", ipw=(0.9, 0.8, 1.0)) for i in range(4)]                # flagged: not counted
    )
    assert rv.flag_metrics(cells)["not_flagged"] == {"n": 11, "any_fails": 5, "only_ipw_fails": 3, "snipw_or_dr_fails": 2}


def test_an_estimate_that_is_not_a_number_counts_as_failed_and_is_counted(rv):
    cells = [make_cell(seed=i) for i in range(8)]
    cells[0]["est"]["snipw"] = [None, None, None]               # no weight at all: the ratio has no value
    cells[1]["est"]["dr"] = [0.7, None, None]                   # a value with no interval
    fail = rv.failures(cells)
    assert fail["snipw"].tolist() == [True] + [False] * 7 and fail["robust"].tolist() == [True] + [False] * 7
    assert not fail["dr"].any()
    snipw = rv.estimator_summary(cells, "snipw", np.random.default_rng(0))
    dr = rv.estimator_summary(cells, "dr", np.random.default_rng(0))
    clean = rv.estimator_summary(cells, "ipw", np.random.default_rng(0))
    assert (snipw["estimates_not_a_number"], snipw["intervals_missing"]) == (1, 1)
    assert (dr["estimates_not_a_number"], dr["intervals_missing"]) == (0, 1)
    assert (clean["estimates_not_a_number"], clean["intervals_missing"]) == (0, 0)


def test_the_first_version_of_the_flag_is_kept_whole(rv):
    # A share of the log chosen at 5,000 rounds, with the floors it was scored with on the first reporting run.
    base = dict(ess=2000.0, ess_ratio=0.4, clipped_share=0.0, mean_weight=1.0, mean_weight_se=0.01, unsupported=0.0)
    assert rv.first_flag_level(base) == "reliable"
    assert rv.first_flag_level({**base, "ess_ratio": 0.13}) == "caution"                  # under 13.5% of the log
    assert rv.first_flag_level({**base, "ess_ratio": 0.14}) == "reliable"
    assert rv.first_flag_level({**base, "ess_ratio": 0.039}) == "unreliable"              # under 4%
    assert rv.first_flag_level({**base, "clipped_share": 0.0011}) == "unreliable"         # over 0.1% clipped
    assert rv.first_flag_level({**base, "clipped_share": 0.0009}) == "reliable"
    assert rv.first_flag_level({**base, "ess": 99.0, "ess_ratio": 0.5}) == "unreliable"   # under 100 rounds
    assert rv.first_flag_level({**base, "mean_weight": 1.2}) == "caution"
    assert rv.first_flag_level({**base, "mean_weight": 1.5}) == "unreliable"
    assert rv.first_flag_level({**base, "mean_weight": 1.5, "mean_weight_se": 0.5}) == "reliable"
    assert rv.first_flag_level({**base, "unsupported": 0.02}) == "caution"
    assert rv.first_flag_level({**base, "unsupported": 0.06}) == "unreliable"
    assert rv.FIRST_FLAG == {"ess_caution": 0.135, "ess_unreliable": 0.04, "ess_absolute": 100.0, "clip_unreliable": 0.001}


def test_first_version_metrics_score_that_flag_not_the_shipped_one(rv):
    cells = (
        [make_cell(seed=i, ess=2000.0, flag="unreliable") for i in range(4)] +                           # first version: reliable
        [make_cell(seed=10 + i, ess=500.0, flag="reliable", ipw=(0.9, 0.8, 1.0)) for i in range(3)] +    # 10% of the log: caution
        [make_cell(seed=20 + i, ess=150.0, flag="reliable", dr=(0.9, 0.8, 1.0)) for i in range(2)]       # 3% of the log: unreliable
    )
    m = rv.first_version_metrics(cells)
    assert m["levels"] == {"reliable": 4, "caution": 3, "unreliable": 2}
    assert m["robust_by_level"]["unreliable"]["k"] == 2 and m["robust_by_level"]["caution"]["k"] == 0
    c = m["flagged_vs_any"]
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (5, 0, 0, 4)
    u = m["unreliable_vs_robust"]
    assert (u["tp"], u["fp"], u["fn"], u["tn"]) == (2, 0, 0, 7)


def test_calibrated_rules_are_scored_where_they_were_not_chosen(rv):
    # Calibration chose "effective rounds < 700" for one family and "predicted relative standard error > 0.025" for another.
    calibration = {"flag": {"levels": {"caution": {
        "target": "any", "chosen": "predicted relative standard error",
        "families": {
            "effective rounds": {"thresholds": 1, "rule": {"primary": {"name": "effective rounds", "score": "ess", "side": "below",
                                                                     "threshold": 700.0}, "secondary": None}},
            "predicted relative standard error": {"thresholds": 1, "rule": {
                "primary": {"name": "predicted relative standard error", "score": "rse", "side": "above", "threshold": 0.025},
                "secondary": None}},
        }}}}}
    cells = (
        [make_cell(seed=i, ess=500.0, rse=0.02, ipw=(0.9, 0.8, 1.0)) for i in range(4)] +     # fails; only the rounds rule fires
        [make_cell(seed=10 + i, ess=900.0, rse=0.03) for i in range(2)] +                     # passes; only the score fires
        [make_cell(seed=20 + i, ess=900.0, rse=0.02) for i in range(4)]                       # passes; neither fires
    )
    scored = rv.calibrated_rules_out_of_sample(cells, calibration)["caution"]
    assert scored["target"] == "any" and scored["chosen"] == "predicted relative standard error"
    rounds, score = scored["rules"]["effective rounds"], scored["rules"]["predicted relative standard error"]
    assert (rounds["tp"], rounds["fp"], rounds["fn"], rounds["tn"]) == (4, 0, 0, 6) and rounds["f1"] == pytest.approx(1.0)
    assert (score["tp"], score["fp"], score["fn"], score["tn"]) == (0, 2, 4, 4) and score["f1"] == 0.0
    assert rounds["thresholds"] == 1 and rounds["rule"]["primary"]["threshold"] == 700.0
    assert rv.calibrated_rules_out_of_sample(cells, None) is None            # no calibration file beside the results


def test_the_previous_version_of_the_flag_is_kept_whole(rv):
    # One score, SNIPW's and DR's, for both levels; the mean-weight and support floors; no floor on effective rounds.
    base = dict(ess=2000.0, rse=0.02, mean_weight=1.0, mean_weight_se=0.01, unsupported=0.0)
    assert rv.previous_flag_level(base) == "reliable"
    assert rv.previous_flag_level({**base, "rse": 0.026}) == "caution"
    assert rv.previous_flag_level({**base, "rse": 0.043}) == "unreliable"
    assert rv.previous_flag_level({**base, "rse": 0.01, "ess": 20.0}) == "reliable"          # what the review objected to
    assert rv.previous_flag_level({**base, "rse": None, "ess": 500.0}) == "caution"
    assert rv.previous_flag_level({**base, "rse": None, "ess": 300.0}) == "unreliable"
    assert rv.previous_flag_level({**base, "mean_weight": 1.5}) == "unreliable"
    assert rv.previous_flag_level({**base, "unsupported": 0.02}) == "caution"
    assert rv.PREVIOUS_FLAG == {"caution": 0.025, "unreliable": 0.0425}


def test_every_earlier_version_is_scored_on_the_same_evaluations(rv):
    cells = [make_cell(seed=i, ess=400.0, rse=0.03, rse_ipw=0.06, ipw=(0.9, 0.8, 1.0)) for i in range(4)]
    for c in cells:
        c["ess_ratio"] = 0.3                                     # 30% of the log: the uploaded flag and the first version pass it
    versions = rv.earlier_versions(cells)
    assert set(versions) == {"uploaded", "first", "previous"}
    assert versions["uploaded"]["levels"]["reliable"] == 4 and versions["first"]["levels"]["reliable"] == 4
    assert versions["previous"]["levels"]["caution"] == 4        # 3% is past the previous version's 2.5%
    assert versions["previous"]["flagged_vs_any"]["tp"] == 4 and versions["uploaded"]["flagged_vs_any"]["fn"] == 4


def test_a_trial_run_cannot_overwrite_the_committed_results(rv, capsys):
    with pytest.raises(SystemExit):
        rv.main(["report", "--seeds", "2"])                      # the default --out is results/
    assert "trial runs" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        rv.main(["calibrate", "--seeds", "2"])


def test_a_trial_run_scores_the_flag_on_its_own_seeds_never_on_the_reporting_ones(rv, monkeypatch):
    import argparse

    used = []
    monkeypatch.setattr(rv, "FLAG_CONDITIONS", {"1,000 rounds": {"n_rounds": 1000}})
    monkeypatch.setattr(rv, "UNSEEN_CONDITIONS", {})

    def fake_pool(worker, jobs, workers, label):
        used.extend(job[0] for job in jobs)
        return [{"seed": job[0], "new": [make_cell(seed=job[0])]} for job in jobs]

    monkeypatch.setattr(rv, "run_pool", fake_pool)
    out = rv.flag_transfer(argparse.Namespace(seeds=3, workers=1), None)
    assert used == [90_000, 90_001, 90_002] and out["seeds"] == {"first": 90_000, "count": 3}
    used.clear()
    out = rv.flag_transfer(argparse.Namespace(seeds=None, workers=1), None)
    assert used == list(range(50_000, 50_100)) and out["seeds"] == {"first": 50_000, "count": 100}


def test_report_percentages_round_one_way_and_never_hide_a_remainder():
    import importlib.util
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("validation_report", ROOT / "scripts" / "validation_report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    assert report.pct(0.865, 0) == "87%" and report.pct(0.125, 1) == "12.5%" and report.pct(None) == "n/a"
    # A rate and its interval are rounded the same way as a plain percentage (173 of 200 is 87%, not 86%).
    assert report.ci({"rate": 0.865, "low": 0.8095, "high": 0.9095}, 0) == "87% (81 to 91)"
    # 498 of 500 is not "100%", and 2 of 500 is not "0%"; the counts are always shown.
    assert report.pct_of(498, 500) == "99.6% (498 of 500)"
    assert report.pct_of(2, 500) == "0.4% (2 of 500)"
    assert report.pct_of(500, 500) == "100% (500 of 500)" and report.pct_of(0, 3) == "0% (0 of 3)"
    assert report.pct_of(0, 0) == "n/a (0 of 0)" and report.pct_of(141, 311) == "45% (141 of 311)"


def test_the_pooled_bootstrap_is_also_run_at_the_earlier_settings(rv):
    # Item 4 asks for coverage and width before and after: the same resampling schemes at the earlier cap of 20.
    small = {"n_rounds": 600, "n_deployments": 2, "n_bootstrap": 100}
    out = rv.loop_worker((90_001, dict(small), True, True, False))
    assert set(out["pooled_old"]["schemes"]) == set(rv.BLOCK_SCHEMES) == set(out["pooled"]["schemes"])
    assert out["pooled_old"]["truth"] == pytest.approx(out["pooled"]["truth"], abs=1e-12)        # the same logs
    before, after = out["pooled_old"]["schemes"]["rows"], out["pooled"]["schemes"]["rows"]
    assert before["snipw"][0] == pytest.approx(after["snipw"][0], abs=1e-12)                     # SNIPW is never capped
    assert all(c["clip"] == 20.0 for c in out["old"]) and all(c["clip"] == pytest.approx(600 ** 0.5) for c in out["new"])
    # The block recomputed alone is what a full run gives for the same seed.
    assert rv.old_settings_run(90_001, dict(small), True)["pooled_old"] == out["pooled_old"]


def test_the_earlier_settings_block_can_be_recomputed_alone_without_touching_the_rest(rv, monkeypatch, tmp_path):
    import json

    scheme = {k: [0.70, 0.69, 0.71] for k in ("ipw", "snipw", "dr", "dros")}
    canned = {"truth": 0.705, "schemes": {name: scheme for name in rv.BLOCK_SCHEMES}}
    asked = []

    def fake_pool(worker, jobs, workers, label):
        asked.append((worker, list(jobs)))
        return [{"seed": seed, "pooled": canned} for seed in jobs]

    monkeypatch.setattr(rv, "run_pool", fake_pool)
    before = {"feedback_loop": {"reporting": {"seeds": {"first": 10_000, "count": 2}, "pooled_over_rounds": {"kept": 1}}},
              "flag_transfer": {"kept": 2}}
    (tmp_path / "validation.json").write_text(json.dumps(before))
    assert rv.main(["report", "--only", "pooled_old", "--seeds", "2", "--out", str(tmp_path)]) == 0
    after = json.loads((tmp_path / "validation.json").read_text())
    assert asked == [(rv.pooled_old_worker, [10_000, 10_001])]                 # the reporting seeds, earlier settings
    block = after["feedback_loop"]["reporting"].pop("pooled_over_rounds_old_settings")
    assert set(block) == set(rv.BLOCK_SCHEMES)
    assert block["rows"]["dr"]["coverage"]["k"] == 2 and block["rows"]["dr"]["mean_width"] == pytest.approx(0.02)
    assert after.pop("blocks_recomputed_alone") == ["pooled_old"]
    assert after == before                                                     # nothing else was run again
