import numpy as np
import pytest

from vega_compute import gpu, readback


def test_mutable_owned_fallback():
    raw = np.arange(4, dtype="f")
    result = readback.as_array(raw.tobytes())
    assert result.flags.writeable
    np.testing.assert_array_equal(result, raw)


def test_view():
    raw = bytearray(16)
    result = readback.as_array(memoryview(raw))
    result[0] = 5
    assert np.frombuffer(raw, dtype="f")[0] == 5


@pytest.mark.gpu
def test_independent_after_destroy():
    wgpu = pytest.importorskip("wgpu")
    try:
        device = gpu.device()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    buf = device.create_buffer(
        size=257 * 4, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
    )
    x = np.arange(257, dtype=np.float32)
    y = x + 1
    a = readback.transfer(device.queue, buf, x, False)
    b = readback.transfer(device.queue, buf, y, False)
    buf.destroy()
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, y)
    assert a.flags.writeable and not a.flags.owndata
    a[:] = -2
    np.testing.assert_array_equal(b, y)
    np.testing.assert_array_equal(x + 1, y)


@pytest.mark.gpu
def test_benchmark():
    pytest.importorskip("wgpu")
    try:
        device = gpu.device()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    data = readback.benchmark(device, 257, 4)
    for k in ("copy", "view"):
        assert len(data[k]["samples_ns"]) == 4
        assert data[k]["median_ns"] > 0


@pytest.mark.gpu
def test_cli(tmp_path):
    import json

    from vega_compute import transfers

    pytest.importorskip("wgpu")
    try:
        gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    output = tmp_path / "view.json"
    transfers.main(
        ["--compare-readback", "--sizes", "257", "--reps", "4", "--output", str(output)]
    )
    report = json.loads(output.read_text())
    assert report["mode"] == "readback"
    assert set(report["sizes"]["257"]) == {"copy", "view"}
