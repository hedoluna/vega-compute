import json

import numpy as np
import pytest

from vega_compute import compute


def test_rectangular():
    a = np.ones((2, 3))
    b = np.ones((3, 4))
    np.testing.assert_array_equal(compute.matmul(a, b), a @ b)
    with pytest.raises(ValueError):
        compute.matmul(a, b, "vulkan")
    with pytest.raises(ValueError):
        compute.matmul(a, b, steps=2)


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_bad_steps(steps):
    with pytest.raises(ValueError):
        compute.matmul([[1]], [[2]], steps=steps)


def test_profile(tmp_path, monkeypatch):
    file = tmp_path / "test.json"
    a = np.eye(128, dtype=np.float32)
    monkeypatch.setattr(compute, "identity", lambda: {"driver": 1})

    def fail(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(compute.gpu, "run", fail)
    for data in (
        "{",
        json.dumps({"identity": {"driver": 2}, "sizes": {"128": {"tile": 8}}}),
    ):
        file.write_text(data)
        assert compute.selected(128, file) == 0
    file.write_text(
        json.dumps({"identity": {"driver": 1}, "sizes": {"128x2": {"tile": 8}}})
    )
    assert compute.selected(128, file) == 0
    with pytest.warns(RuntimeWarning):
        np.testing.assert_array_equal(compute.matmul(a, a, steps=2, profile=file), a)
    with pytest.raises(RuntimeError):
        compute.matmul(a, a, "vulkan")


@pytest.mark.gpu
@pytest.mark.parametrize("tile,steps,n", [(4, 1, 128), (8, 2, 640), (4, 3, 128)])
def test_vulkan(tile, steps, n):
    pytest.importorskip("wgpu")
    try:
        compute.gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    rng = np.random.default_rng(42)
    a, b = (
        rng.standard_normal((n, n), dtype=np.float32) / np.float32(np.sqrt(n))
        for _ in range(2)
    )
    expected = compute.matmul(a, b, "cpu", steps=steps)
    result = compute.matmul(a, b, "vulkan", tile=tile, steps=steps)
    np.testing.assert_allclose(result, expected, atol=2e-6, rtol=1e-4)


def test_profile_cache_refresh(tmp_path, monkeypatch):
    file = tmp_path / "profile.json"
    monkeypatch.setattr(compute, "identity", lambda: {"driver": 1})

    def save(tile):
        temp = tmp_path / "next.json"
        temp.write_text(
            json.dumps({"identity": {"driver": 1}, "sizes": {"128": {"tile": tile}}})
        )
        temp.replace(file)

    save(4)
    assert compute.selected(128, file) == 4
    before = compute._load_profile.cache_info()
    assert compute.selected(128, file) == 4
    assert compute._load_profile.cache_info().hits == before.hits + 1
    save(8)
    assert compute.selected(128, file) == 8
    file.unlink()
    assert compute.selected(128, file) == 0


def test_stability():
    from vega_compute.__main__ import combine, recommend

    noisy = {0: [10] * 5, 4: [8] * 5, 8: [1, 1, 1, 12, 12]}
    assert recommend(noisy)[0] == 4
    assert recommend({0: [10] * 4, 8: [9] * 4})[0] == 0
    assert recommend({0: [10] * 4, 8: [8, 8, 8, 11]})[0] == 8
    previous = {"samples_ms": {"0": [10] * 4, "8": [12] * 4}}
    current = {"tile": 8, "samples_ms": {"0": [10] * 4, "8": [7] * 4}}
    assert combine(current, previous)["tile"] == 0
    assert combine({"tile": 8}, current)["tile"] == 8
