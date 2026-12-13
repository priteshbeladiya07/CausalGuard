"""Format/plumbing tests for the real-log track.

Everything here runs on synthetic files laid out like Open Bandit Dataset campaign files. It
checks that such files load into the contract and that the cross-policy check runs end to end.
It is not evidence about ZOZO's data: tests/test_open_bandit.py runs the real sample when it
is on disk, and scripts/run_open_bandit.py produces the reported numbers.
"""
import io

import numpy as np
import pytest

from causalguard.engine import params
from causalguard.engine.pipeline import ContractError
from causalguard.engine.real_logs import (CONTRACT_TEMPLATE, ParsedLog, demo_csv_bytes, generate_demo_logs,
                                          parse_log_csv, run_real_log)


@pytest.fixture(scope="module")
def demo():
    frames = generate_demo_logs(n=12000)
    return {name: parse_log_csv(io.BytesIO(demo_csv_bytes(frame))) for name, frame in frames.items()}


def config(**overrides):
    clean, errors = params.validate("real_log", {**params.defaults("real_log"), "n_bootstrap": 200, **overrides})
    assert not errors, errors
    return clean


def test_open_bandit_layout_is_recognised(demo):
    stats = demo["bts"].stats()
    assert stats["layout"] == "obd"
    assert stats["rows"] == 12000 and stats["n_actions"] == 20 and stats["n_positions"] == 3
    assert stats["context_dim"] > 0 and stats["reward_is_binary"]
    assert demo["random"].stats()["pscore_min"] == pytest.approx(0.05)


def test_contract_layout_and_template_parse():
    log = parse_log_csv(io.BytesIO(CONTRACT_TEMPLATE.encode()))
    assert log.layout == "contract" and log.n == 5
    assert log.action_labels == ["0", "1", "2", "3"]
    assert log.position_labels == ["1", "2", "3"]


def test_invalid_rows_are_dropped_and_counted():
    raw = b"action,reward,pscore\n0,1,0.5\n1,0,0.5\n1,x,0.5\n0,1,0\n1,1,1.5\n,1,0.2\n"
    log = parse_log_csv(io.BytesIO(raw))
    assert log.n == 2 and log.rows_read == 6
    assert log.stats()["dropped"] == {"missing action": 1, "missing or non-numeric reward": 1,
                                      "propensity of zero or less": 1, "propensity above 1": 1}


@pytest.mark.parametrize("raw, fragment", [
    (b"", "empty"),
    (b"a,b\n1,2\n", "Required columns are missing"),
    (b"action,reward,pscore\n1,1,0\n2,0,2\n", "No usable rows"),
    (b"action,reward,pscore\n1,1,0.5\n1,0,0.5\n", "single action"),
])
def test_unusable_files_are_rejected_with_a_reason(raw, fragment):
    with pytest.raises(ContractError) as error:
        parse_log_csv(io.BytesIO(raw))
    assert fragment in str(error.value)


def test_row_limit_is_enforced():
    raw = b"action,reward,pscore\n" + b"".join(b"%d,1,0.5\n" % (i % 2) for i in range(30))
    with pytest.raises(ContractError):
        parse_log_csv(io.BytesIO(raw), max_rows=20)


def test_parsed_logs_survive_a_round_trip_to_disk(demo, tmp_path):
    path = tmp_path / "log.npz"
    demo["bts"].save(path)
    loaded = ParsedLog.load(path)
    assert loaded.action_labels == demo["bts"].action_labels
    assert np.array_equal(loaded.action_code, demo["bts"].action_code)
    assert np.allclose(loaded.pscore, demo["bts"].pscore) and np.allclose(loaded.context, demo["bts"].context)
    assert np.array_equal(loaded.position_code, demo["bts"].position_code)


def test_format_plumbing_cross_check_recovers_the_simulated_random_click_rate(demo):
    result = run_real_log(config(), demo["bts"], demo["random"])
    rows = {e["key"]: e for e in result["estimates"]}
    assert result["observed"]["value"] == pytest.approx(demo["random"].reward.mean())
    assert rows["naive"]["relative_error"] > 0.3 and rows["naive"]["consistent"] is False
    assert rows["dr"]["relative_error"] < 0.12 and rows["dr"]["consistent"] is True
    assert rows["snipw"]["relative_error"] < 0.15
    assert result["verdict"]["outcome"] == "agrees"
    assert result["contract"]["n_actions"] == 20


def test_format_plumbing_reverse_direction_estimates_the_reference_policy(demo):
    result = run_real_log(config(target_policy="reference"), demo["random"], demo["bts"])
    rows = {e["key"]: e for e in result["estimates"]}
    assert rows["dr"]["relative_error"] < 0.15
    assert result["target"]["kind"] == "reference"
    assert result["diagnostics"]["unsupported_mass"] == pytest.approx(0.0)


def test_reference_policy_needs_a_reference_log(demo):
    with pytest.raises(ContractError):
        run_real_log(config(target_policy="reference"), demo["bts"], None)


def test_without_a_reference_there_is_no_cross_check(demo):
    result = run_real_log(config(), demo["bts"], None)
    assert result["observed"] is None and result["verdict"]["outcome"] == "no_reference"
    assert all(e["consistent"] is None for e in result["estimates"])


def test_declaring_more_items_than_were_seen_lowers_the_uniform_probability(demo):
    # A high clipping threshold keeps every weight intact, so halving the target probability
    # must halve the IPW estimate exactly.
    seen = run_real_log(config(clip=1000), demo["bts"], None)
    more = run_real_log(config(clip=1000, n_items=40), demo["bts"], None)
    assert more["contract"]["n_actions"] == 40
    ipw_seen = next(e for e in seen["estimates"] if e["key"] == "ipw")["value"]
    ipw_more = next(e for e in more["estimates"] if e["key"] == "ipw")["value"]
    assert ipw_more == pytest.approx(ipw_seen / 2)
    assert more["diagnostics"]["unsupported_mass"] == pytest.approx(0.5)


def test_an_infinite_value_in_a_numeric_feature_does_not_break_the_run():
    # "inf" passes for a number when the column is read, and a z-score of it is not a number at all.
    import io

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 600
    frame = pd.DataFrame({"action": rng.integers(0, 3, n), "reward": rng.integers(0, 2, n),
                          "propensity": np.full(n, 1 / 3), "x_age": rng.normal(40, 10, n), "x_spend": rng.normal(5, 2, n)})
    frame["x_spend"] = frame["x_spend"].astype(object)
    frame.loc[3, "x_spend"] = "inf"
    frame.loc[9, "x_spend"] = "-inf"
    log = parse_log_csv(io.BytesIO(frame.to_csv(index=False).encode()))
    assert np.isfinite(log.context).all()
    assert "x_age" in log.context_names                      # the clean column is still a number
    assert "x_spend" not in log.context_names                # the other one is not treated as a clean number
    clean, errors = params.validate("real_log", {**params.defaults("real_log"), "n_bootstrap": 100})
    assert not errors
    result = run_real_log(clean, log, None)
    assert all(np.isfinite(e["value"]) for e in result["estimates"] if e["value"] is not None)
