import numpy as np
import pytest

from vega_compute import fusion, gpu
from vega_compute.chain import Chain
from vega_compute.saxpy import Saxpy


@pytest.mark.parametrize("steps", [True, 0, -1, 17, 2.2, "2"])
def test_invalid_depth(steps):
    with pytest.raises(ValueError):
        fusion.shader(steps)


@pytest.fixture
def device():
    pytest.importorskip("wgpu")
    try:
        return gpu.device()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")


@pytest.mark.gpu
@pytest.mark.parametrize("steps", [1, 2, 3, 6, 12, 16])
def test_fusion(device, steps, monkeypatch):
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(257, dtype=np.float32) for _ in range(2))
    y[:3] = 0.125
    x[:3] = np.float32(-0.5 * (1 - 0.8**steps))
    x[0] = np.nextafter(x[0], np.float32(-1))
    x[2] = np.nextafter(x[2], np.float32(0))
    ref = x
    for _ in range(steps):
        ref = np.float32(1.25) * ref + y
    batched = Chain(device, x, y)
    fused = Saxpy(device, x, y, shader=fusion.shader(steps))
    calls = []
    dispatch = Saxpy.dispatch

    def track(self, **kwargs):
        calls.append(len(kwargs.get("bindings", (None,))))
        return dispatch(self, **kwargs)

    monkeypatch.setattr(Saxpy, "dispatch", track)
    results = [
        batched.batched(steps),
        batched.batched(steps, copy=False),
        fused.full(),
        fused.full(copy=False),
    ]
    assert calls == [steps, steps, 1, 1]
    x.fill(0)
    fused.full()
    for i, result in enumerate(results):
        assert result.flags.writeable and result.flags.owndata == (i % 2 == 0)
        np.testing.assert_allclose(result, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
def test_report(device, tmp_path):
    import json

    path = tmp_path / "report.json"
    fusion.main(
        ["--sizes", "257", "--steps", "1", "6", "--reps", "5", "--output", str(path)]
    )
    report = json.loads(path.read_text())
    assert "host" not in report["device"]
    for k in ("1", "6"):
        row = report["sizes"]["257"][k]
        assert set(row) == {
            "cpu",
            "batched_copy",
            "batched_view",
            "fused_copy",
            "fused_view",
        }
        for series in row.values():
            assert len(series["samples_ns"]) == 5
            assert series["median_ns"] > 0
            assert series["max_abs_error"] >= 0


def test_unbalanced(tmp_path):
    with pytest.raises(SystemExit):
        fusion.main(["--reps", "6", "--output", str(tmp_path / "report.json")])
