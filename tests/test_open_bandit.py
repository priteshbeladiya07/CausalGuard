"""The Open Bandit Dataset track: the large-file loader, the bts policy, and the runner script.

The first group needs no download. It builds small files in the dataset's folder layout, so it
is a format/plumbing test like tests/test_real_logs_format_plumbing.py.

The last group runs on ZOZO's real rounds and is skipped unless the official sample is on disk:

    python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small

(or point CAUSALGUARD_OBD_DIR at any folder holding bts/ and random/).
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from causalguard.engine import params
from causalguard.engine.pipeline import (ContractError, evaluate_rows, evaluate_target, fit_reward_model,
                                         fit_reward_model_rows)
from causalguard.engine.real_logs import (OPEN_BANDIT_ITEMS, bts_action_dist, demo_csv_bytes, generate_demo_logs,
                                          load_open_bandit, open_bandit_file, parse_log_csv, prepare_real_log,
                                          read_bts_prior, read_open_bandit_log, run_real_log)

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = Path(os.environ.get("CAUSALGUARD_OBD_DIR", ROOT / "data" / "open_bandit_dataset_small"))
needs_real_data = pytest.mark.skipif(not (REAL_DIR / "bts" / "all" / "all.csv").exists(),
                                     reason="the Open Bandit sample is not on disk (see the module docstring)")


def config(**overrides):
    clean, errors = params.validate("real_log", {**params.defaults("real_log"), "n_bootstrap": 200, **overrides})
    assert not errors, errors
    return clean


@pytest.fixture(scope="module")
def frames():
    return generate_demo_logs(n=6000, seed=3)


@pytest.fixture(scope="module")
def tree(frames, tmp_path_factory):
    """Synthetic files arranged like the dataset: <root>/<policy>/<campaign>/<campaign>.csv."""
    root = tmp_path_factory.mktemp("obd_layout")
    for policy in ("bts", "random"):
        frame = frames[policy].copy()
        for j in range(5):                                   # the real files carry dozens of these
            frame[f"user-item_affinity_{j}"] = 0.0
        folder = root / policy / "all"
        folder.mkdir(parents=True)
        frame.to_csv(folder / "all.csv", index=True)
    return root


# ------------------------------------------------------------------------------ the large-file loader
def test_large_file_loader_matches_the_upload_parser(frames, tree):
    uploaded = parse_log_csv(io.BytesIO(demo_csv_bytes(frames["bts"])))
    loaded = load_open_bandit(tree, "bts", "all")
    assert loaded.layout == "obd" and loaded.n == uploaded.n == 6000
    assert loaded.action_labels == uploaded.action_labels and loaded.position_labels == uploaded.position_labels
    assert np.array_equal(loaded.action_code, uploaded.action_code)
    assert np.array_equal(loaded.position_code, uploaded.position_code)
    assert np.array_equal(loaded.reward, uploaded.reward) and np.allclose(loaded.pscore, uploaded.pscore)
    # Same one-hot context, read as categories instead of strings; the affinity columns are skipped.
    assert loaded.context_names == uploaded.context_names
    assert np.array_equal(loaded.context, uploaded.context)
    assert not any("affinity" in name for name in loaded.context_names)


def test_large_file_loader_reads_in_chunks_and_agrees(tree):
    whole = read_open_bandit_log(open_bandit_file(tree, "random", "all"))
    chunked = read_open_bandit_log(open_bandit_file(tree, "random", "all"), chunk_rows=700)
    assert np.array_equal(whole.action_code, chunked.action_code)
    assert whole.context_names == chunked.context_names and np.array_equal(whole.context, chunked.context)


def test_max_rows_keeps_a_reproducible_random_sample_not_a_prefix(tree):
    path = open_bandit_file(tree, "bts", "all")
    full = read_open_bandit_log(path)
    a = read_open_bandit_log(path, max_rows=1500, seed=5)
    b = read_open_bandit_log(path, max_rows=1500, seed=5)
    assert a.n == 1500 and a.rows_read == 6000 and a.dropped["not sampled (max_rows)"] == 4500
    assert np.array_equal(a.action_code, b.action_code)
    assert not np.array_equal(a.reward, full.reward[:1500]) or not np.array_equal(a.pscore, full.pscore[:1500])
    assert abs(a.pscore.mean() - full.pscore.mean()) < 0.02


# ------------------------------------------------------------------------------ the context columns
def feature_frame(n=400, seed=0, **features):
    """A small table in the dataset's layout whose user features are given by the caller."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"item_id": rng.integers(0, 5, n), "position": rng.integers(1, 4, n),
                          "click": rng.integers(0, 2, n), "propensity_score": rng.uniform(0.05, 0.5, n)})
    for name, values in features.items():
        frame[name] = values
    return frame


def awkward_features():
    """Feature columns of the kinds a real log can hold and a tidy synthetic one does not."""
    import pandas as pd
    rng = np.random.default_rng(1)
    n = 400
    abc = rng.choice(["a", "b", "c"], n, p=[0.5, 0.3, 0.2])
    stu = rng.choice(["s", "t", "u"], n, p=[0.5, 0.3, 0.2])
    some_missing = pd.Series(abc, dtype=object)
    some_missing[rng.random(n) < 0.2] = np.nan
    mostly_missing = pd.Series(abc, dtype=object)
    mostly_missing[rng.random(n) < 0.7] = np.nan
    second_place_tie = np.array((["zz", "aa", "mm"] * 133) + ["aa"])            # aa 134; zz and mm 133 each, zz first
    top_tie = np.array(["zz", "aa"] * 150 + ["mm"] * 100)                      # zz and aa tie at 150, zz first
    sixty = np.array([f"L{i:03d}" for i in rng.permutation(np.repeat(np.arange(60), 7))[:n]])   # ties at the cap
    return {
        "plain": dict(user_feature_0=abc, user_feature_1=stu),
        "an empty column between two real ones": dict(user_feature_0=abc, user_feature_1=np.nan, user_feature_2=stu),
        "a column with one level": dict(user_feature_0=abc, user_feature_1="only", user_feature_2=stu),
        "some values missing": dict(user_feature_0=some_missing, user_feature_1=stu),
        "most values missing": dict(user_feature_0=mostly_missing, user_feature_1=stu),
        "a tie for second place": dict(user_feature_0=second_place_tie, user_feature_1=stu),
        "a tie for the most common level": dict(user_feature_0=top_tie, user_feature_1=stu),
        "more levels than the cap, with ties": dict(user_feature_0=sixty, user_feature_1=stu),
    }


def level_text(series):
    """A feature value as the loader names it: its text, and "nan" for a missing value."""
    return series.map(lambda v: "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))


def expected_context_names(frame):
    """The rule, worked out the slow way: most common level first, ties in order of first appearance,
    at most 40 levels, and the first one is the reference and gets no column."""
    names = []
    for col in [c for c in frame.columns if c.startswith("user_feature")]:
        seen = {}
        for row, value in enumerate(level_text(frame[col])):
            count, first = seen.get(value, (0, row))
            seen[value] = (count + 1, first)
        ordered = sorted(seen, key=lambda v: (-seen[v][0], seen[v][1]))[:40]
        names.extend(f"{col}={level}" for level in ordered[1:])
    return names


def read_every_way(frame, folder):
    """The same table through the upload parser, the large-file loader, and the loader in small chunks."""
    raw = frame.to_csv(index=True).encode()
    path = folder / "all.csv"
    path.write_bytes(raw)
    return {"upload": parse_log_csv(io.BytesIO(raw)), "large file": read_open_bandit_log(path),
            "large file in chunks": read_open_bandit_log(path, chunk_rows=37)}


@pytest.mark.parametrize("case", sorted(awkward_features()))
def test_every_context_column_is_the_indicator_it_is_named_after(case, tmp_path):
    frame = feature_frame(**awkward_features()[case])
    expected = expected_context_names(frame)
    for how, log in read_every_way(frame, tmp_path).items():
        assert log.context_names == expected, (case, how)
        assert log.context.shape == (len(frame), len(expected)), (case, how)
        for j, name in enumerate(log.context_names):
            col, level = name.split("=", 1)
            wanted = (level_text(frame[col]) == level).to_numpy(dtype=float)
            assert np.array_equal(np.asarray(log.context[:, j], dtype=float), wanted), (case, how, name)


@pytest.mark.parametrize("case", sorted(awkward_features()))
def test_the_two_loaders_build_the_same_context(case, tmp_path):
    logs = read_every_way(feature_frame(**awkward_features()[case]), tmp_path)
    for how in ("large file", "large file in chunks"):
        assert logs[how].context_names == logs["upload"].context_names, (case, how)
        assert np.array_equal(logs[how].context, logs["upload"].context), (case, how)


def test_loader_refuses_unknown_names_and_missing_files(tmp_path):
    with pytest.raises(ContractError):
        open_bandit_file(tmp_path, "epsilon-greedy", "all")
    with pytest.raises(ContractError):
        open_bandit_file(tmp_path, "bts", "kids")
    with pytest.raises(ContractError):
        load_open_bandit(tmp_path, "bts", "all")
    (tmp_path / "plain.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ContractError):
        read_open_bandit_log(tmp_path / "plain.csv")


# ------------------------------------------------------------------------------ block-reduced pipeline
@pytest.mark.parametrize("model_kind", ["additive", "per_action"])
def test_block_reduced_path_gives_the_same_numbers_as_the_matrix_path(frames, model_kind):
    logged = parse_log_csv(io.BytesIO(demo_csv_bytes(frames["bts"].iloc[:3000])))
    reference = parse_log_csv(io.BytesIO(demo_csv_bytes(frames["random"].iloc[:3000])))
    prepared = prepare_real_log(config(target_policy="reference", model_kind=model_kind), logged, reference)
    data, table = prepared.data, prepared.target_table

    q_hat = fit_reward_model(data, n_folds=3, rng=np.random.default_rng(1), model_kind=model_kind)
    matrix = evaluate_target(data, table[data.position], q_hat, clip=20.0, n_bootstrap=100, ci_level=0.95,
                             rng=np.random.default_rng(2))
    q_logged, dm = fit_reward_model_rows(data, table, n_folds=3, rng=np.random.default_rng(1),
                                         model_kind=model_kind, block_rows=257)
    rows = evaluate_rows(data, table, q_logged, dm, clip=20.0, n_bootstrap=100, ci_level=0.95,
                         rng=np.random.default_rng(2))
    for a, b in zip(matrix["estimates"], rows["estimates"]):
        assert a["key"] == b["key"]
        assert b["value"] == pytest.approx(a["value"], rel=1e-12, abs=1e-15)
        assert b["low"] == pytest.approx(a["low"], rel=1e-12) and b["high"] == pytest.approx(a["high"], rel=1e-12)
    assert rows["diagnostics"]["ess"] == pytest.approx(matrix["diagnostics"]["ess"])
    assert rows["diagnostics"]["unsupported_mass"] == pytest.approx(matrix["diagnostics"]["unsupported_mass"])
    assert rows["diagnostics"]["flag"] == matrix["diagnostics"]["flag"]


# ------------------------------------------------------------------------------ the bts policy
def test_bts_action_dist_matches_known_answers():
    # Two identical arms: each is first half the time, and second the other half.
    same = bts_action_dist(np.array([3.0, 3.0]), np.array([5.0, 5.0]), len_list=2, n_sim=200_000,
                           rng=np.random.default_rng(0))
    assert same.shape == (2, 2) and np.allclose(same, 0.5, atol=0.005)
    # P(Beta(2, 1) > Beta(1, 1)) = 2/3 exactly.
    two = bts_action_dist(np.array([2.0, 1.0]), np.array([1.0, 1.0]), len_list=1, n_sim=300_000,
                          rng=np.random.default_rng(1))
    assert two[0, 0] == pytest.approx(2 / 3, abs=0.004)
    many = bts_action_dist(np.linspace(1, 30, 12), np.full(12, 40.0), len_list=3, n_sim=50_000,
                           rng=np.random.default_rng(2))
    assert many.shape == (3, 12) and np.allclose(many.sum(axis=1), 1.0)
    assert many[0].argmax() == 11 and many[0, 11] > many[2, 11]        # the best arm is mostly shown first


def test_bts_prior_file_is_read_without_a_yaml_library(tmp_path):
    path = tmp_path / "prior_bts.yaml"
    path.write_text("all:\n  alpha:\n    - 47.0\n    - 8.0\n    - 62.0\n  beta:\n    - 12198.0\n    - 3566.0\n    - 15993.0\n"
                    "men:\n  alpha:\n    - 1.0\n    - 2.0\n  beta:\n    - 3.0\n    - 4.0\n")
    alpha, beta = read_bts_prior(path, "all")
    assert alpha.tolist() == [47.0, 8.0, 62.0] and beta.tolist() == [12198.0, 3566.0, 15993.0]
    assert read_bts_prior(path, "men")[1].tolist() == [3.0, 4.0]
    with pytest.raises(ContractError):
        read_bts_prior(path, "women")


def test_a_supplied_policy_is_aligned_by_item_id_and_checked(frames):
    logged = parse_log_csv(io.BytesIO(demo_csv_bytes(frames["random"].iloc[:2000])))
    k = len(logged.action_labels)
    probs = np.zeros((3, k))
    probs[:, 7] = 1.0                                                   # always show item 7
    result = run_real_log(config(clip=1000), logged, None, target_item_probs=probs, target_label="Always item 7")
    assert result["target"] == {"kind": "supplied", "label": "Always item 7"}
    shown_seven = logged.action_code == logged.action_labels.index("7")
    ipw = next(e for e in result["estimates"] if e["key"] == "ipw")["value"]
    # Uniform logging over k items: IPW is k times the share of rounds that showed item 7 and were clicked.
    assert ipw == pytest.approx(k * np.mean(shown_seven * logged.reward))

    with pytest.raises(ContractError):
        run_real_log(config(), logged, None, target_item_probs=np.full((3, k), 0.5))        # does not sum to one
    with pytest.raises(ContractError):
        run_real_log(config(), logged, None, target_item_probs=np.full((3, k + 4), 1 / (k + 4)))   # wrong catalogue
    with pytest.raises(ContractError):
        run_real_log(config(), logged, None, target_item_probs=np.full((2, k), 1 / k))      # wrong positions


def test_a_one_row_policy_applies_to_every_position(frames):
    logged = parse_log_csv(io.BytesIO(demo_csv_bytes(frames["random"].iloc[:2000])))
    k = len(logged.action_labels)
    flat = run_real_log(config(), logged, None, target_item_probs=np.full(k, 1 / k))
    uniform = run_real_log(config(), logged, None)
    assert [e["value"] for e in flat["estimates"]] == pytest.approx([e["value"] for e in uniform["estimates"]])


# ------------------------------------------------------------------------------ the runner script
def test_runner_script_format_plumbing(tree, tmp_path, capsys, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The synthetic tree has 20 items in its one campaign, not the 80 of the real "all" campaign.
    monkeypatch.setitem(module.OPEN_BANDIT_ITEMS, "all", 20)
    out, md = tmp_path / "r.json", tmp_path / "r.md"
    code = module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100",
                        "--out", str(out), "--markdown", str(md)])
    assert code == 0
    results = json.loads(out.read_text())
    assert set(results["campaigns"]["all"]) == {"bts_to_random", "random_to_bts"}
    assert results["dataset"]["files"]["bts/all"]["rows"] == 6000
    run = results["campaigns"]["all"]["bts_to_random"]
    assert [e["key"] for e in run["estimates"]] == ["naive", "dm", "ipw", "snipw", "dr", "dros"]
    assert all(e["low"] <= e["value"] <= e["high"] for e in run["estimates"] if e["key"] != "dm")
    text = md.read_text()
    assert "bts → random" in text and "random → bts" in text and "DR with shrinkage" in text
    assert text == capsys.readouterr().out.rstrip("\n") + "\n"
    # Synthetic files in the dataset's layout are not ZOZO's rounds, however few rows they have.
    described = results["dataset"]["description"]
    assert "official" not in described and "real" not in described and "ZOZO" not in described
    assert "layout" in described and "6,000" in described
    assert results["dataset"]["official_sample"] is False


def test_runner_script_accepts_every_interval_level_it_offers(tree, tmp_path, capsys, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(module.OPEN_BANDIT_ITEMS, "all", 20)
    widths = {}
    for level in ("0.90", "0.95", "0.99"):
        out = tmp_path / f"r{level}.json"
        code = module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100", "--ci-level", level,
                            "--out", str(out)])
        capsys.readouterr()
        assert code == 0, level
        results = json.loads(out.read_text())
        assert results["settings"]["ci_level"] == float(level)
        dr = next(e for e in results["campaigns"]["all"]["bts_to_random"]["estimates"] if e["key"] == "dr")
        widths[level] = dr["high"] - dr["low"]
    assert widths["0.90"] < widths["0.95"] < widths["0.99"]          # the same resamples, cut at wider quantiles


def test_runner_checks_its_inputs_before_it_reads_a_single_log(tree, tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "r.json"
    # A prior file that is not there: said at once, not after the first campaign has been worked through.
    with pytest.raises(SystemExit) as stop:
        module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100", "--out", str(out),
                     "--bts-prior", str(tmp_path / "no_such_prior.yaml")])
    said = capsys.readouterr().err
    assert stop.value.code != 0 and "no_such_prior.yaml" in said and "reading" not in said and not out.exists()
    # A campaign folder that is not there: the same, before the campaigns that are there are run.
    with pytest.raises(SystemExit) as stop:
        module.main(["--data-dir", str(tree), "--campaigns", "all", "men", "--n-bootstrap", "100", "--out", str(out)])
    said = capsys.readouterr().err
    assert stop.value.code != 0 and "men" in said and "bts -> random" not in said and not out.exists()
    # Settings the engine would refuse: the same.
    with pytest.raises(SystemExit) as stop:
        module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "7", "--out", str(out)])
    said = capsys.readouterr().err
    assert stop.value.code != 0 and "Bootstrap resamples" in said and "reading" not in said and not out.exists()


def test_runner_saves_each_campaign_as_it_finishes(tree, tmp_path, capsys, monkeypatch):
    import importlib.util
    import shutil

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    two = tmp_path / "two_campaigns"                             # the same synthetic files under a second campaign name
    shutil.copytree(tree, two)
    for policy in ("bts", "random"):
        shutil.copytree(two / policy / "all", two / policy / "men")
        (two / policy / "men" / "all.csv").rename(two / policy / "men" / "men.csv")
    monkeypatch.setitem(module.OPEN_BANDIT_ITEMS, "all", 20)
    monkeypatch.setitem(module.OPEN_BANDIT_ITEMS, "men", 20)
    out = tmp_path / "r.json"
    on_disk = []
    real = module.evaluate_campaign

    def spy(args, campaign, logs, prior_path):
        saved = json.loads(out.read_text()) if out.exists() else None
        on_disk.append(None if saved is None else (sorted(saved["campaigns"]), saved["complete"]))
        return real(args, campaign, logs, prior_path)

    monkeypatch.setattr(module, "evaluate_campaign", spy)
    assert module.main(["--data-dir", str(two), "--campaigns", "all", "men", "--n-bootstrap", "100", "--out", str(out)]) == 0
    capsys.readouterr()
    # When the second campaign started, the first was already saved, in a file that says it is not finished.
    assert on_disk == [None, (["all"], False)]
    final = json.loads(out.read_text())
    assert final["complete"] is True and sorted(final["campaigns"]) == ["all", "men"]


def test_runner_can_run_without_a_cap_and_with_a_cap_of_any_size(tree, tmp_path, capsys, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(module.OPEN_BANDIT_ITEMS, "all", 20)
    values = {}
    for clip in ("0", "none", "2", "25000"):               # automatic, none (obp's default), a cap that bites, a huge one
        out, md = tmp_path / f"clip_{clip}.json", tmp_path / f"clip_{clip}.md"
        code = module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100", "--clip", clip,
                            "--out", str(out), "--markdown", str(md)])
        capsys.readouterr()
        assert code == 0, clip
        results = json.loads(out.read_text())
        run = results["campaigns"]["all"]["bts_to_random"]
        values[clip] = ({e["key"]: e["value"] for e in run["estimates"]}, run["diagnostics"]["clip"], md.read_text())
    assert values["none"][1] is None and "not capped" in values["none"][2]
    assert values["0"][1] == pytest.approx(np.sqrt(6000)) and values["25000"][1] == 25000.0 and values["2"][1] == 2.0
    assert values["2"][0]["ipw"] < values["none"][0]["ipw"]                  # a cap of 2 really is applied
    assert values["25000"][0]["dr"] == pytest.approx(values["none"][0]["dr"])   # no weight comes near 25,000
    assert values["none"][0]["snipw"] == pytest.approx(values["2"][0]["snipw"])  # SNIPW is never capped
    for bad in ("0.5", "-3", "lots"):
        with pytest.raises(SystemExit):
            module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100", "--clip", bad])
        assert "--clip" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100", "--max-rows", "0"])
    assert "--max-rows" in capsys.readouterr().err


def test_runner_report_says_whose_click_rate_the_frozen_prior_policy_is_compared_with(tree, tmp_path, capsys, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(module.OPEN_BANDIT_ITEMS, "all", 20)
    prior = tmp_path / "prior.yaml"
    prior.write_text("all:\n  alpha:\n" + "".join("  - 1.0\n" for _ in range(20)) + "  beta:\n" + "".join("  - 30.0\n" for _ in range(20)))
    md = tmp_path / "r.md"
    assert module.main(["--data-dir", str(tree), "--campaigns", "all", "--n-bootstrap", "100", "--bts-simulations", "2000",
                        "--bts-prior", str(prior), "--markdown", str(md)]) == 0
    capsys.readouterr()
    text = md.read_text()
    frozen = text[text.index("obp's replication"):]
    # The frozen-prior sampler was never deployed: the click rate beside it is the learning policy's.
    assert "in its own log" not in frozen and "has no log of its own" in frozen
    assert "in its own log" in text[:text.index("obp's replication")]
    assert "not a confidence interval for the policy's value" in text           # the direct method's interval


# ------------------------------------------------------------------------------ ZOZO's real rounds
@needs_real_data
@pytest.mark.parametrize("campaign", ["all", "men", "women"])
def test_real_sample_loads_with_the_documented_shape(campaign):
    random_log = load_open_bandit(REAL_DIR, "random", campaign)
    bts_log = load_open_bandit(REAL_DIR, "bts", campaign)
    k = OPEN_BANDIT_ITEMS[campaign]
    assert random_log.layout == "obd" and random_log.n > 0 and not random_log.stats()["dropped"]
    assert len(random_log.action_labels) <= k and random_log.position_labels == ["1", "2", "3"]
    # The random policy shows every item with the same probability at every position.
    assert np.allclose(random_log.pscore, 1.0 / k)
    assert set(np.unique(random_log.reward)) <= {0.0, 1.0} and 0 < random_log.reward.mean() < 0.05
    # bts's recorded propensities are far from uniform, and change over the logging week.
    assert bts_log.pscore.min() < 0.1 / k and bts_log.pscore.max() > 5.0 / k
    assert random_log.context.shape[1] > 10 and not any("affinity" in n for n in random_log.context_names)


@needs_real_data
def test_runner_recognises_the_official_sample_by_its_checksums(tmp_path, capsys):
    import importlib.util
    import shutil

    spec = importlib.util.spec_from_file_location("run_open_bandit", ROOT / "scripts" / "run_open_bandit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "r.json"
    assert module.main(["--data-dir", str(REAL_DIR), "--campaigns", "women", "--n-bootstrap", "100", "--out", str(out)]) == 0
    results = json.loads(out.read_text())
    assert results["dataset"]["official_sample"] is True
    assert "official small sample of ZOZO's Open Bandit Dataset" in results["dataset"]["description"]
    assert results["dataset"]["files"]["bts/women"]["sha256"] == module.OFFICIAL_SAMPLE_SHA256["bts/women"]
    # One changed byte and it is no longer the official sample, whatever its row count.
    copy = tmp_path / "copy"
    shutil.copytree(REAL_DIR, copy)
    path = copy / "random" / "women" / "women.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    assert module.main(["--data-dir", str(copy), "--campaigns", "women", "--n-bootstrap", "100", "--out", str(out)]) == 0
    capsys.readouterr()
    altered = json.loads(out.read_text())
    assert altered["dataset"]["official_sample"] is False and "official" not in altered["dataset"]["description"]


@needs_real_data
def test_real_sample_cross_policy_check_runs_in_both_directions():
    logs = {p: load_open_bandit(REAL_DIR, p, "all") for p in ("bts", "random")}
    forward = run_real_log(config(n_items=80), logs["bts"], logs["random"])
    backward = run_real_log(config(n_items=80, target_policy="reference"), logs["random"], logs["bts"])
    for run, observed_from in ((forward, "random"), (backward, "bts")):
        assert run["contract"]["n_actions"] == 80 and run["contract"]["n_positions"] == 3
        assert run["observed"]["value"] == pytest.approx(logs[observed_from].reward.mean())
        for row in run["estimates"]:
            assert np.isfinite(row["value"]) and row["low"] <= row["value"] <= row["high"]
    # Under uniform logging the weights are bounded, so the reverse direction has far better overlap.
    assert backward["diagnostics"]["ess_ratio"] > 3 * forward["diagnostics"]["ess_ratio"]
    assert backward["diagnostics"]["clipped_share"] == 0.0
    # From bts the weights reach the hundreds; the gate must say so.
    assert forward["diagnostics"]["max_weight"] > 50 and forward["diagnostics"]["flag"]["level"] != "reliable"
