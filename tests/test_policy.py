"""Thread policy selection: calibrated values over safe defaults."""

import json

import pytest

from vega_compute import policy


def write_policy(tmp_path, policies, name="policy.json"):
    target = tmp_path / name
    target.write_text(json.dumps({"policies": policies}), encoding="utf8")
    return target


def test_defaults_without_file(tmp_path):
    missing = tmp_path / "absent.json"
    assert policy.load(missing) == {"stencil_2d": 16, "chain_1d": 6}


def test_file_overrides_defaults(tmp_path):
    source = write_policy(tmp_path, {"stencil_2d": 8, "chain_1d": 4})
    loaded = policy.load(source)
    assert loaded == {"stencil_2d": 8, "chain_1d": 4}
    assert policy.threads_for("stencil_2d", source) == 8
    assert policy.threads_for("chain_1d", source) == 4


def test_partial_file_keeps_other_default(tmp_path):
    source = write_policy(tmp_path, {"chain_1d": 3})
    assert policy.threads_for("stencil_2d", source) == 16
    assert policy.threads_for("chain_1d", source) == 3


def test_invalid_json_raises(tmp_path):
    target = tmp_path / "broken.json"
    target.write_text("{not json", encoding="utf8")
    with pytest.raises(ValueError, match="Invalid policy JSON"):
        policy.load(target)


@pytest.mark.parametrize("content", ["[]", "null", '{"policies": 3}'])
def test_non_dict_policy_structure_raises(tmp_path, content):
    target = tmp_path / "structure.json"
    target.write_text(content, encoding="utf8")
    with pytest.raises(TypeError, match="policies"):
        policy.load(target)


def test_non_integer_policy_raises(tmp_path):
    source = write_policy(tmp_path, {"stencil_2d": "many"})
    with pytest.raises(ValueError, match="positive integer"):
        policy.threads_for("stencil_2d", source)


def test_unknown_policy_name_raises(tmp_path):
    source = write_policy(tmp_path, {})
    with pytest.raises(ValueError, match="Unknown policy"):
        policy.threads_for("matmul", source)


def test_environment_variable_selects_file(tmp_path, monkeypatch):
    source = write_policy(tmp_path, {"stencil_2d": 2}, name="env-policy.json")
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(source))
    assert policy.threads_for("stencil_2d") == 2


def test_slope_auto_resolution_uses_policy(tmp_path, monkeypatch):
    from vega_compute import slope
    from vega_compute.threads import thread_limit

    monkeypatch.setenv(
        "VEGA_COMPUTE_POLICY",
        str(write_policy(tmp_path, {"stencil_2d": 4})),
    )
    limit = thread_limit()
    assert slope.resolve_threads(None) == min(4, limit)
    assert slope.resolve_threads(limit) == limit
    with pytest.raises(ValueError):
        slope.resolve_threads(limit + 1)
