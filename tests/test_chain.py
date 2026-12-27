import numpy as np
import pytest

from vega_compute import chain, gpu


@pytest.mark.parametrize("steps", [0, -1, True, 2.5])
def test_bad_steps(steps):
    with pytest.raises(ValueError):
        chain.validate_steps(steps)


def test_cpu():
    x = np.array([2, -1], dtype="f")
    y = np.array([1, 3], dtype="f")
    np.testing.assert_array_equal(chain.cpu(x, y, 2), [5.375, 5.1875])
    np.testing.assert_array_equal(x, [2, -1])


@pytest.mark.gpu
def test_chains(monkeypatch):
    pytest.importorskip("wgpu")
    try:
        adapter = gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    device = adapter.request_device_sync()
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(257, dtype=np.float32) for _ in range(2))
    original = x.copy(), y.copy()
    job = chain.Chain(device, x, y)
    calls = []
    dispatches = []
    dispatch = job.job.dispatch

    def track_dispatch(*args, **kwargs):
        dispatches.append(len(kwargs.get("bindings", (None,))))
        return dispatch(*args, **kwargs)

    monkeypatch.setattr(job.job, "dispatch", track_dispatch)
    for name in ("write_buffer", "read_buffer"):
        fn = getattr(device.queue, name)

        def spy(*args, fn=fn, name=name, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        monkeypatch.setattr(device.queue, name, spy)
    for steps in (1, 2, 3, 6, 2):
        ref = x
        for _ in range(steps):
            ref = np.float32(1.25) * ref + y
        for run, uploads, reads, submits in (
            (job.roundtrip, 2 * steps, steps, steps),
            (job.separate, 2, 1, steps),
            (job.batched, 2, 1, 1),
        ):
            calls.clear()
            dispatches.clear()
            result = run(steps)
            np.testing.assert_allclose(result, ref, rtol=1e-5, atol=1e-6)
            assert calls.count("write_buffer") == uploads
            assert calls.count("read_buffer") == reads
            assert dispatches == [steps // submits] * submits
        np.testing.assert_array_equal(x, original[0])
        np.testing.assert_array_equal(y, original[1])


@pytest.mark.gpu
def test_chain_report(tmp_path):
    import json
    import subprocess
    import sys

    pytest.importorskip("wgpu")
    try:
        gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    output = tmp_path / "chain.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "vega_compute.chain",
            "--sizes",
            "257",
            "--steps",
            "1",
            "2",
            "--reps",
            "4",
            "--output",
            str(output),
        ],
        check=True,
    )
    data = json.loads(output.read_text())
    assert "host" not in data["device"]
    for key in ("1", "2"):
        row = data["sizes"]["257"][key]
        assert set(row) == {"cpu", "roundtrip", "separate", "batched"}
        for series in row.values():
            assert len(series["samples_ns"]) == 4
            assert series["median_ns"] > 0
