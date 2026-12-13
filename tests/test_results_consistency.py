"""What is typed into the code from the saved results must equal the saved results.

``scripts/run_validation.py calibrate`` chooses the flag's thresholds and the weight cap, and they are
then typed into the engine by hand. A few numbers shown on the site are typed from ``report``. These
tests read results/calibration.json and results/validation.json and fail if the code and the files
have drifted apart, or if RESULTS.md is not what the files produce.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def calibration():
    return json.loads((RESULTS / "calibration.json").read_text())


@pytest.fixture(scope="module")
def validation():
    return json.loads((RESULTS / "validation.json").read_text())


def script(name):
    sys.path.insert(0, str(ROOT / "scripts"))             # the scripts import each other by bare name
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return module


def test_flag_thresholds_are_the_ones_calibration_chose(calibration):
    from causalguard.engine import diagnostics as D

    levels = calibration["flag"]["levels"]
    assert levels["caution"]["target"] == "any" and levels["unreliable"]["target"] == "robust"
    for level, score, threshold, fallback in (
            ("caution", "rse_ipw", D.RELATIVE_SE_IPW_CAUTION, D.ESS_CAUTION),          # IPW's own predicted standard error
            ("unreliable", "rse", D.RELATIVE_SE_UNRELIABLE, D.ESS_UNRELIABLE)):       # SNIPW's and DR's
        chosen = levels[level]
        assert chosen["rule"]["primary"]["score"] == score and chosen["rule"]["secondary"] is None, level
        assert chosen["rule"]["primary"]["threshold"] == threshold, level
        best = max(chosen["families"].values(), key=lambda family: family["f1"])["f1"]
        assert chosen["families"][chosen["chosen"]]["f1"] >= best - 0.01, level       # the script's own criterion
        # The fallback for logs whose rewards are not given: the same calibration's best count of effective rounds.
        assert chosen["families"]["effective rounds"]["rule"]["primary"]["threshold"] == fallback, level


def test_the_default_weight_cap_is_the_rule_calibration_chose(calibration):
    from causalguard.engine import params
    from causalguard.engine.estimators import AUTO_CLIP, resolve_clip

    assert calibration["clip_rule"]["chosen"] == "sqrt(n)"
    passing = {name for name, row in calibration["clip_rule"]["candidates"].items() if row["passes"]}
    widths = {name: calibration["clip_rule"]["candidates"][name]["mean_width"] for name in passing}
    assert min(widths, key=widths.get) == "sqrt(n)"                       # the narrowest of the rules that pass
    assert resolve_clip(AUTO_CLIP, 10_000) == 100.0
    for kind in ("simulation", "benchmark", "real_log"):
        assert params.defaults(kind)["clip"] == AUTO_CLIP, kind


def test_the_saved_files_come_from_the_seed_sets_the_script_names(calibration, validation):
    rv = script("run_validation")
    as_spec = lambda s: (s["first"], s["count"])                          # noqa: E731
    assert as_spec(calibration["seeds"]) == rv.CALIBRATION_SEEDS
    assert as_spec(calibration["flag"]["seeds"]) == rv.FLAG_CALIBRATION_SEEDS
    for block in (validation["naive_vs_dr"]["reporting"], validation["feedback_loop"]["reporting"],
                  validation["gamma"], validation["stress"]):
        assert as_spec(block["seeds"]) == rv.REPORTING_SEEDS
    for block in (validation["naive_vs_dr"]["old_seeds"], validation["feedback_loop"]["old_seeds"]):
        assert as_spec(block["seeds"]) == rv.OLD_SEEDS
    assert as_spec(validation["flag_transfer"]["seeds"]) == rv.TRANSFER_SEEDS


def test_the_reported_numbers_were_produced_with_the_thresholds_now_in_the_code(validation):
    rv = script("run_validation")
    now = rv.current_flag_thresholds()
    # Two constants were added after the reported runs: the rule for a cap set tighter than the automatic one.
    # It cannot have been in play, because every reported run used the automatic cap (checked just below);
    # tests/test_engine_estimators.py checks that the rule is silent there.
    added_later = {"TIGHT_CAP_CLIPPED_CAUTION", "TIGHT_CAP_CLIPPED_UNRELIABLE"}
    assert added_later <= set(now)
    assert validation["settings"]["current_flag"] == {k: v for k, v in now.items() if k not in added_later}
    rounds = 5000                                             # the benchmark's logged rounds per period
    assert validation["feedback_loop"]["reporting"]["new"]["mean_clip"] == pytest.approx(rounds ** 0.5)
    assert validation["settings"]["old_flag"] == rv.OLD_FLAG
    assert validation["settings"]["old_settings"] == rv.OLD_SETTINGS


def test_the_no_confounder_numbers_shown_beside_a_gamma_result_are_the_reported_ones(validation):
    from causalguard.engine.sensitivity import NO_CONFOUNDER_CHECK as shown

    none, strong = validation["gamma"]["levels"]["none"], validation["gamma"]["levels"]["strong"]
    assert none["hidden_reward"] == 0.0 and none["hidden_policy"] == 0.0
    assert shown["datasets"] == none["datasets"]
    for key in ("median", "p05", "p95"):
        assert shown[key] == pytest.approx(none["critical_gamma"][key], abs=0.005), key
    for threshold, share in shown["share_at_or_below"].items():
        assert share == pytest.approx(none["warns_at_or_below"][threshold]["rate"], abs=0.0005), threshold
    assert shown["median_with_strong_confounder"] == pytest.approx(strong["critical_gamma"]["median"], abs=0.005)
    assert shown["mean_abs_apparent_lift"] == pytest.approx(none["mean_abs_apparent_lift"], abs=0.0005)


def test_the_lab_numbers_on_the_home_page_are_the_reported_ones(validation):
    from causalguard import content
    from causalguard.engine import params

    reporting = validation["naive_vs_dr"]["reporting"]
    block = reporting["new"]
    assert content.LAB["seeds"] == reporting["seeds"]["count"]
    assert content.LAB["rounds"] == params.defaults("simulation")["n_rounds"]
    assert content.LAB["true_value"] == pytest.approx(block["mean_truth"], abs=0.0005)
    assert content.LAB["naive_off_by"] == pytest.approx(block["estimators"]["naive"]["mean_abs_error"]["value"], abs=0.0005)
    assert content.LAB["dr_off_by"] == pytest.approx(block["estimators"]["dr"]["mean_abs_error"]["value"], abs=0.0005)


def test_the_pilot_explanation_on_the_home_page_is_the_stored_search():
    from causalguard import content
    from causalguard.engine import params

    search = json.loads((RESULTS / "pilot_consistency_lab.json").read_text())
    rows = {row["drift"]: row for row in search["by_drift"]["rows"]}
    assert content.LAB["default_drift"] == params.defaults("simulation")["drift"] == min(rows)
    assert content.LAB["pilot_drift"] == search["closest_drift"]
    assert content.LAB["naive_off_by_at_pilot_drift"] == pytest.approx(rows[search["closest_drift"]]["naive_off_by"], abs=0.0005)
    # The claim itself: at that drift the naive error is the pilot's, and at the default it is not.
    pilot = search["pilot"]["naive_off_by"]
    assert abs(rows[search["closest_drift"]]["naive_off_by"] - pilot) < 0.002 < abs(rows[min(rows)]["naive_off_by"] - pilot)
    blocks = search["blocks_at_closest_drift"]
    for name in ("true_value", "dr_off_by"):
        assert blocks["range"][name][0] <= search["pilot"][name] <= blocks["range"][name][1], name


def test_results_md_is_what_the_saved_results_produce():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        build = script("results_markdown").build
        assert (ROOT / "RESULTS.md").read_text(encoding="utf-8") == build(RESULTS)
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def test_the_full_open_bandit_run_is_complete_and_is_what_the_documents_quote():
    full = json.loads((RESULTS / "open_bandit_full.json").read_text())
    assert full["complete"] is True and set(full["campaigns"]) == {"all", "men", "women"}
    files = full["dataset"]["files"]
    assert sum(f["rows"] for f in files.values()) == 26_892_285 and all(f["rows"] == f["rows_in_file"] for f in files.values())
    assert full["settings"]["max_rows"] is None and full["settings"]["clip"] == 0.0        # every round, the automatic cap
    runs = [full["campaigns"][c][k] for c in ("all", "men", "women") for k in ("bts_to_random", "random_to_bts")]
    rel = {key: [next(e for e in run["estimates"] if e["key"] == key)["relative_error"] for run in runs]
           for key in ("naive", "dm", "ipw", "snipw", "dr", "dros")}
    agrees = {key: sum(next(e for e in run["estimates"] if e["key"] == key)["consistent"] for run in runs) for key in rel}
    # The sentences in README.md and in the summary of RESULTS.md.
    assert 0.235 <= min(rel["naive"]) and max(rel["naive"]) < 0.435 and agrees["naive"] == 0
    assert 0.0075 <= min(rel["dr"]) and max(rel["dr"]) < 0.0685 and agrees["dr"] == 6
    men = full["campaigns"]["men"]["random_to_bts"]
    assert men["diagnostics"]["flag"]["level"] == "reliable"
    assert all(0.065 < e["relative_error"] < 0.085 for e in men["estimates"] if e["key"] in ("ipw", "snipw", "dr", "dros"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "24% to 43% off" in readme and "0.8% to 6.8% off" in readme and "6 of 6 runs" in readme
    # The provenance record names every log with the counts the run found.
    record = (RESULTS / "one_off_checks.md").read_text(encoding="utf-8")
    for name, f in files.items():
        policy, campaign = name.split("/")
        row = next(line for line in record.splitlines() if line.startswith(f"| {policy}/{campaign}/{campaign}.csv"))
        assert f"| {f['rows']:,} | {f['clicks']:,} |" in row, name
