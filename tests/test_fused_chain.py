"""Public fused 1D chain: policy-aware, serial fallback below ~1M elements."""

import numpy as np
import pytest

from vega_compute import fused_chain as module
from vega_compute.chain import cpu
from vega_compute.fused_chain import fused_chain


def sample_vectors(n=256, seed=3):
    rng = np.random.default_rng(seed)
    x, y = (rng.standard_normal(n).astype(np.float32) for _ in range(2))
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def test_parity_with_numpy_below_threshold():
    x, y = sample_vectors()
    assert np.array_equal(fused_chain(x, y, 3), cpu(x, y, 3))


def test_explicit_threads_match_serial():
    x, y = sample_vectors()
    auto = fused_chain(x, y, 4)
    forced = fused_chain(x, y, 4, threads=2)
    assert np.array_equal(auto, forced)


def test_result_independent_of_thread_count():
    x, y = sample_vectors()
    one = fused_chain(x, y, 4, threads=1)
    auto = fused_chain(x, y, 4, threads=None)
    assert np.array_equal(one, auto)


def test_auto_small_input_leaves_pool_untouched():
    import numba as nb

    before = nb.get_num_threads()
    x, y = sample_vectors()
    fused_chain(x, y, 2)
    assert nb.get_num_threads() == before


def test_auto_parallel_uses_calibrated_policy(tmp_path, monkeypatch):
    import numba as nb

    policy_file = tmp_path / "policy.json"
    policy_file.write_text('{"policies": {"chain_1d": 2}}', encoding="utf8")
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(policy_file))
    monkeypatch.setattr(module, "SERIAL_THRESHOLD", 256)

    x, y = sample_vectors(256)  # exactly at the threshold: parallel path
    calls = []
    original = nb.set_num_threads

    def spy(count):
        calls.append(count)
        return original(count)

    monkeypatch.setattr(nb, "set_num_threads", spy)
    before = nb.get_num_threads()
    out = fused_chain(x, y, 2)
    assert calls == [2, before]  # set to the policy, then restored
    assert nb.get_num_threads() == before
    assert np.array_equal(out, cpu(x, y, 2))


def test_mask_restored_after_explicit_parallel():
    import numba as nb

    before = nb.get_num_threads()
    x, y = sample_vectors()
    fused_chain(x, y, 4, threads=2)
    assert nb.get_num_threads() == before


def test_validation():
    x, y = sample_vectors()
    with pytest.raises(ValueError):
        fused_chain(x, y, 0)
    with pytest.raises(ValueError):
        fused_chain(x, y, 17)
    short, _ = sample_vectors(128)
    with pytest.raises(ValueError):
        fused_chain(short, y, 2)
    with pytest.raises(ValueError):
        fused_chain(x, y, 2, threads=0)


def test_resolve_threads_policy(monkeypatch, tmp_path):
    policy_file = tmp_path / "policy.json"
    policy_file.write_text('{"policies": {"chain_1d": 3}}', encoding="utf8")
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(policy_file))
    limit = module.thread_limit()
    assert module.resolve_threads(None) == min(3, limit)
    assert module.resolve_threads(1) == 1
    assert module.resolve_threads(limit) == limit
    with pytest.raises(ValueError):
        module.resolve_threads(limit + 1)
    with pytest.raises(ValueError):
        module.resolve_threads(2.5)
