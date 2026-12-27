import json
import subprocess
import sys

import numpy as np
import pytest

from vega_compute import gpu


def require_gpu():
    pytest.importorskip("wgpu")
    try:
        return gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")


@pytest.mark.gpu
def test_no_timers_and_partial_group():
    device = require_gpu().request_device_sync()
    from vega_compute.saxpy import Saxpy

    x = np.arange(257, dtype="f")
    y = x[::-1].copy()
    job = Saxpy(device, x, y)
    assert job.ticks() is None
    original = 1.25 * x + y
    x += 1
    y *= 2
    np.testing.assert_array_equal(job.resident(), original)
    np.testing.assert_array_equal(job.full(), 1.25 * x + y)
    np.testing.assert_array_equal(job.resident(), 1.25 * x + y)


@pytest.mark.gpu
def test_report(tmp_path):
    adapter = require_gpu()
    file = tmp_path / "probe.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "vega_compute.saxpy",
            "--sizes",
            "257",
            "1048576",
            "--reps",
            "3",
            "--output",
            str(file),
        ],
        check=True,
    )
    data = json.loads(file.read_text())
    assert data["device"]["backend"] == "Vulkan"
    for n in ("257", "1048576"):
        result = data["sizes"][n]
        for name in ("cpu", "full", "resident"):
            assert len(result[name]["samples_ns"]) == 3
            assert result[name]["median_ns"] > 0
    if "timestamp-query" in adapter.features:
        assert len(data["sizes"]["1048576"]["gpu_pass_ns"]) == 3
        valid = [t for t in data["sizes"]["1048576"]["gpu_pass_ns"] if t is not None]
        assert valid and min(valid) > 0


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(4),
        np.ones((2, 2), dtype="f"),
        np.ones(8, dtype="f")[::2],
        np.ones(3, dtype="f"),
    ],
)
def test_bad_input_before_device_access(bad):
    from vega_compute.saxpy import Saxpy

    with pytest.raises(ValueError):
        Saxpy(None, np.ones(4, dtype="f"), bad)
