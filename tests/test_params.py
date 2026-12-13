"""Parameter definitions: defaults, bounds and presets."""
import pytest

from causalguard.engine import params


@pytest.mark.parametrize("kind", ["simulation", "benchmark", "sensitivity", "real_log"])
def test_defaults_validate_cleanly(kind):
    clean, errors = params.validate(kind, params.defaults(kind))
    assert errors == {}
    assert set(clean) == {p.key for p in params.PARAM_SETS[kind]}
    assert isinstance(clean["ci_level"], float)


def test_out_of_range_and_malformed_values_are_reported_per_field():
    _, errors = params.validate("simulation", {"n_rounds": 10, "drift": "fast", "mode": "sideways",
                                               "n_actions": 2.5, "seed": True})
    assert errors["n_rounds"] == "Logged rounds per period must be between 500 and 50,000."
    assert errors["drift"].endswith("must be a number.")
    assert "choose one" in errors["mode"]
    assert errors["n_actions"].endswith("must be a whole number.")
    assert "seed" in errors


def test_missing_and_blank_values_fall_back_to_defaults():
    clean, errors = params.validate("simulation", {"n_rounds": "", "clip": None})
    assert not errors and clean["n_rounds"] == 5000 and clean["clip"] == 0.0     # 0 = sqrt(n), chosen per log


def test_clipping_threshold_is_automatic_or_at_least_one():
    for value in (0, 1, 20, 1000):
        clean, errors = params.validate("simulation", {"clip": value})
        assert not errors and clean["clip"] == value
    _, errors = params.validate("simulation", {"clip": 0.5})
    assert "0 (automatic) or at least 1" in errors["clip"]
    _, errors = params.validate("real_log", {"clip": -3})
    assert "clip" in errors


def test_numeric_strings_are_accepted_as_a_form_would_send_them():
    clean, errors = params.validate("simulation", {"n_rounds": "2500", "drift": "0.25", "ci_level": "0.99"})
    assert not errors and clean["n_rounds"] == 2500 and clean["drift"] == 0.25 and clean["ci_level"] == 0.99


def test_oversized_benchmarks_are_refused():
    _, errors = params.validate("benchmark", {"n_seeds": 50, "n_rounds": 50000, "n_deployments": 8})
    assert "too large" in errors["n_seeds"]


def test_every_preset_is_valid_and_groups_cover_every_parameter():
    for kind, presets in params.PRESETS.items():
        for preset in presets:
            _, errors = params.validate(kind, {**params.defaults(kind), **preset["values"]})
            assert not errors
        grouped = [p.key for g in params.groups(kind) for p in g["params"]]
        assert sorted(grouped) == sorted(p.key for p in params.PARAM_SETS[kind])
