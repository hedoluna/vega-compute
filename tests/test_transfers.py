import pytest

from vega_compute import transfers


class Queue:
    def __init__(self):
        self.log = []
        self.data = b""

    def write_buffer(self, buf, offset, data):
        self.log.append("write")
        self.data = data.tobytes()

    def submit(self, commands):
        assert commands == []
        self.log.append("submit")

    def on_submitted_work_done_sync(self):
        self.log.append("wait")

    def read_buffer(self, buf):
        self.log.append("read")
        return memoryview(self.data)

    def clock(self):
        self.log.append("time")
        return len(self.log)


def test_phases_and_warmup():
    q = Queue()
    result = transfers.measure(q, object(), 257, 3, clock=q.clock)
    assert q.log[:16] == [
        "time",
        "submit",
        "wait",
        "time",
        "time",
        "write",
        "submit",
        "wait",
        "time",
        "read",
        "time",
        "read",
        "time",
        "time",
        "time",
        "time",
    ]
    assert result["bytes"] == 1028
    for name, duration in {
        "empty": 3,
        "upload": 4,
        "read": 2,
        "copy": 1,
        "roundtrip": 3,
    }.items():
        row = result[name]
        assert isinstance(row, dict)
        assert row["samples_ns"] == [duration] * 3
        assert row["median_ns"] == duration
        if name == "empty":
            assert "GB_s" not in row
        else:
            assert row["GB_s"] == 1028 * (2 if name == "roundtrip" else 1) / duration


@pytest.mark.parametrize("damage", ["last_bit", "short", "stale"])
def test_damage(damage):
    class Broken(Queue):
        def read_buffer(self, buf):
            raw = bytearray(self.data)
            if damage == "last_bit":
                raw[-4] ^= 1
            if damage == "short":
                raw = raw[:-4]
            if damage == "stale":
                raw = getattr(self, "old", raw)
                self.old = raw
            return memoryview(raw)

    with pytest.raises(ArithmeticError):
        transfers.measure(Broken(), object(), 257, 3)


@pytest.mark.parametrize("n,reps", [(0, 3), (-1, 4), (2**32, 4), (10, 0)])
def test_bad_size(n, reps):
    with pytest.raises(ValueError):
        transfers.measure(Queue(), object(), n, reps)


@pytest.mark.gpu
def test_vulkan_report(tmp_path):
    import json

    from vega_compute import gpu

    pytest.importorskip("wgpu")
    try:
        gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    output = tmp_path / "transfers.json"
    transfers.main(
        ["--sizes", "257", "1048576", "--reps", "3", "--output", str(output)]
    )
    data = json.loads(output.read_text())
    assert data["device"]["backend"] == "Vulkan"
    assert "host" not in data["device"]
    for n in (257, 1048576):
        result = data["sizes"][str(n)]
        assert result["bytes"] == 4 * n
        for key in ("empty", "upload", "read", "copy", "roundtrip"):
            assert len(result[key]["samples_ns"]) == 3
            assert result[key]["median_ns"] > 0
        assert result["roundtrip"]["GB_s"] == pytest.approx(
            8 * n / result["roundtrip"]["median_ns"]
        )
