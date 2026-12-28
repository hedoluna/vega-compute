import json

import numpy as np
import pytest

from vega_compute import doctor
from vega_compute.benchmark import benchmark


def test_sync_surrounds_every_call_including_single_reference_warmup():
    events = []
    pending = set()

    class Deferred:
        def __array__(self, dtype=None, copy=None):
            assert not pending
            return np.asarray(42, dtype=dtype)

    def synchronize(name):
        events.append(f"sync {name}")
        pending.discard(name)

    def run(name):
        events.append(name)
        pending.add(name)
        return Deferred()

    result = benchmark(
        {"a": lambda: run("a"), "b": lambda: run("b")},
        reference="b",
        repetitions=2,
        synchronize={"a": lambda: synchronize("a"), "b": lambda: synchronize("b")},
    )
    assert events == [
        event for name in "baabba" for event in (f"sync {name}", name, f"sync {name}")
    ]
    case = result.data["cases"][0]
    assert case["shape"] == "scalar"
    for runner in case["runners"].values():
        assert len(runner["samples_ns"]) == 2
        assert not runner["stats"]["reliable"]


def test_overwriting_a_shared_output_does_not_change_the_reference():
    out = np.zeros(2)

    def overwrite():
        out[0] = 1
        return out

    with pytest.raises(ArithmeticError, match="wrong"):
        benchmark({"ref": lambda: out, "wrong": overwrite}, reference="ref")


def test_numeric_scalar_tolerances_apply_to_later_calls_too():
    values = iter([1.0, 1.0, 1.001])
    with pytest.raises(ArithmeticError, match="approx"):
        benchmark(
            {"ref": lambda: 1.0, "approx": values.__next__},
            reference="ref",
            repetitions=2,
            rtol=0,
            atol=0.0001,
        )
    result = benchmark(
        {"ref": lambda: 1.0, "approx": lambda: 1.001},
        reference="ref",
        repetitions=2,
        rtol=0,
        atol=0.002,
    )
    approx = result.data["cases"][0]["runners"]["approx"]
    assert approx["max_abs_error"] == pytest.approx(0.001)


def test_report_exports_without_device_discovery_or_raw_arguments(
    tmp_path, monkeypatch
):
    def no_devices():
        pytest.fail("benchmark must not probe unrelated devices")

    monkeypatch.setattr(doctor, "diagnose", no_devices)
    monkeypatch.setattr(doctor.gpu, "device", no_devices)
    x = np.arange(6, dtype="f").reshape(2, 3)

    def scale(array, *, factor, label):
        assert array is x and label == "sensitive argument"
        return array * factor

    result = benchmark(
        {"ref": scale, "<other>": scale},
        reference="ref",
        repetitions=2,
        args=(x,),
        kwargs={"factor": 2, "label": "sensitive argument"},
        workload="Scaling",
        workload_id="scale-v1",
        steps=2,
    )
    assert "Scaling" in result.summary() and "ref" in result.summary()
    for ext in ("json", "html", "md"):
        path = tmp_path / f"report.{ext}"
        result.save(path)
        text = path.read_text(encoding="utf-8")
        assert "Scaling" in text and "sensitive argument" not in text
        if ext == "json":
            data = json.loads(text)
            case = data["cases"][0]
            assert case["workload_id"] == "scale-v1"
            assert case["shape"] == "2x3" and case["dtype"] == "float32"
            assert case["steps"] == 2
            assert data["rows"][1]["backend"] == "<other>"
        else:
            assert "&lt;other&gt;" in text and "<other>" not in text
    with pytest.raises(FileExistsError):
        result.save(tmp_path / "report.json")
    with pytest.raises(ValueError):
        result.save(tmp_path / "report.txt")


def test_protocol_discriminates_reductions_without_fingerprinting_input_values():
    def measure(x, **options):
        return benchmark(
            {"sum": lambda a: float(a.sum())},
            reference="sum",
            repetitions=2,
            args=(x,),
            **options,
        ).data["cases"][0]

    x = np.ones(3)
    assert measure(x)["workload_id"] is None
    key = measure(x, workload_id="sum")["protocol_id"]
    assert key == measure(x + 1, workload_id="sum")["protocol_id"]
    assert key != measure(x[:2], workload_id="sum")["protocol_id"]
    assert key != measure(x.astype("f"), workload_id="sum")["protocol_id"]
    assert key != measure(x, workload_id="other")["protocol_id"]
    synced = measure(x, workload_id="sum", synchronize={"sum": lambda: None})
    assert key != synced["protocol_id"]


def test_adaptive_samples_stay_paired_and_end_on_a_rotation():
    result = benchmark(
        {"a": int, "b": int, "c": int}, reference="a", repetitions=15, adaptive=True
    )
    counts = {row["reps"] for row in result.data["rows"]}
    (count,) = counts
    assert 8 <= count <= 15 and count % 3 == 0


@pytest.mark.parametrize(
    "options",
    [
        {"reference": "unknown"},
        {"reference": np.zeros(2)},
        {"repetitions": True},
        {"adaptive": "yes"},
        {"synchronize": {"unknown": int}},
        {"steps": 0},
        {"atol": -1},
        {"rtol": float("inf")},
        {"workload_id": " "},
    ],
)
def test_bad_configuration_does_not_run_user_code(options):
    calls = []

    def unexpected_call():
        calls.append(True)

    with pytest.raises(ValueError):
        benchmark({"ref": unexpected_call}, **({"reference": "ref"} | options))
    assert calls == []
