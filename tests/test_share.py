"""Local exports preserve the experiment without copying local report text."""

import hashlib
import json

import pytest

from vega_compute import share


@pytest.fixture
def report():
    private = r"C:\Users\private-user\profile.json"
    run = {
        "samples_ns": [60, 10, 20],
        "median_ns": 20,
        "first_ns": 100,
        "max_abs_error": 0.0,
        "stats": {"ci95_ns": [10, 60], "reliable": False, "flags": [private]},
        "debug": private,
    }
    return {
        "mode": "full",
        "version": "0.3.0",
        "seed": 42,
        "generated": "2026-01-02T03:04:05+00:00",
        "diagnosis": {
            "cpu": "AMD Ryzen 7 PRO 4750U with Radeon Graphics",
            "logical_cpus": 16,
            "os": "Windows 11 (AMD64)",
            "gpu": "AMD Radeon PRO Graphics",
            "driver": "26.12.1 (AMD proprietary shader compiler)",
            "python": "3.13.2",
            "packages": {
                "numpy": {"status": "available", "version": "2.5.5", "path": private},
                "numba": {"status": "missing", "version": None},
                "private-package": {"version": "1.2"},
            },
            "power": {"ac_line": True, "battery_percent": 72.5, "source": private},
            "sensors": {"source": private, "temperature_c": 78},
            "policy": {"message": private},
            "host": "private-host",
            "user": "private-user",
        },
        "power_end": {"ac_line": False, "battery_percent": 70, "host": private},
        "policies": {"chain_1d": 4, "stencil_2d": 8, "private-policy": 1},
        "cases": [
            {
                "workload": "1D chain",
                "shape": "1048576",
                "steps": 6,
                "runners": {"numpy": run, "cpu_jit": run},
                "protocol_id": "ab" * 32,
                "rotated": True,
                "protocol": {"path": private},
            }
        ],
        "notes": [private],
        "rows": [{"backend": private}],
        "recommendations": [private],
        "diagnosis_text": private,
    }


def test_share_is_an_allowlist_and_hashes_exact_exported_bytes(tmp_path, report):
    path = tmp_path / "private-name.json"
    share.save(report, path)
    raw = path.read_bytes()
    digest = tmp_path / "private-name.json.sha256"
    assert digest.read_text().strip() == hashlib.sha256(raw).hexdigest()
    assert b"private" not in raw and b"2026-01-02" not in raw
    public = json.loads(raw)
    diagnosis = public["diagnosis"]
    assert "sensors" not in diagnosis and "policy" not in diagnosis
    for key in ("cpu", "logical_cpus", "os", "gpu", "driver", "python"):
        assert diagnosis[key] == report["diagnosis"][key]
    assert diagnosis["packages"] == {
        "numpy": {"status": "available", "version": "2.5.5"},
        "numba": {"status": "missing", "version": None},
    }
    assert diagnosis["power"] == {"ac_line": True, "battery_percent": 72.5}
    assert public["power_end"] == {"ac_line": False, "battery_percent": 70}
    assert public["policies"] == {"chain_1d": 4, "stencil_2d": 8}
    case = public["cases"][0]
    assert case["protocol_id"] == "ab" * 32 and case["rotated"] is True
    assert list(case["runners"]) == ["numpy", "cpu_jit"]
    run = case["runners"]["numpy"]
    assert run["samples_ns"] == [60, 10, 20] and run["median_ns"] == 20
    assert run["first_ns"] == 100 and run["max_abs_error"] == 0
    assert run["stats"]["ci95_ns"] == [10, 60]
    assert report["cases"][0]["runners"]["numpy"]["debug"]


def test_even_expected_fields_cannot_carry_free_text(tmp_path, report):
    diagnosis = report["diagnosis"]
    diagnosis.update(
        cpu="Intel(R) Core(TM) i7-1165G7 privatehost",
        gpu="NVIDIA GeForce RTX 3080 (private-user)",
        driver="23.1.0 /home/private",
        os="Linux 6.0.0-private-host (x86_64)",
        python="3.13.3+private",
        logical_cpus="privatehost",
        power={"ac_line": "private", "battery_percent": {"private": 1}},
    )
    diagnosis["packages"]["numpy"].update(status="private", version="1.2+private")
    report["policies"]["chain_1d"] = "private"
    report["cases"][0]["runners"]["numpy"]["stats"]["ci95_ns"] = [10, "private"]
    path = tmp_path / "share.json"
    share.save(report, path)
    assert b"private" not in path.read_bytes()


def test_unrotated_transfer_and_thread_sweeps_keep_only_measurements(tmp_path, report):
    run = {"samples_ns": [20, 30], "median_ns": 25, "note": "private"}
    report["thread_trials"] = {
        "counts": [2],
        "sweeps": {"chain_1d": {"parallel_2": run}, "private": {"numpy": run}},
    }
    report["cases"].append(
        {
            "workload": "Transfer phases",
            "shape": "4194304 bytes",
            "steps": 1,
            "runners": {"upload": run, "read": run},
            "protocol_id": "f" * 64,
            "rotated": False,
        }
    )
    path = tmp_path / "share.json"
    share.save(report, path)
    raw = path.read_bytes()
    assert b"private" not in raw
    public = json.loads(raw)
    transfer = public["cases"][1]
    assert transfer["rotated"] is False
    assert list(transfer["runners"]) == ["upload", "read"]
    sweeps = public["thread_trials"]["sweeps"]
    assert sweeps["chain_1d"]["parallel_2"]["samples_ns"] == [20, 30]


@pytest.mark.parametrize(
    "field", ["mode", "workload", "shape", "runner", "protocol_id", "samples"]
)
def test_unsupported_experiments_fail_before_writing(tmp_path, report, field):
    case = report["cases"][0]
    if field == "mode":
        report["mode"] = "custom"
    elif field == "runner":
        case["runners"]["private"] = case["runners"]["numpy"]
    elif field == "samples":
        case["runners"]["numpy"]["samples_ns"].append("private")
    else:
        case[field] = "private"
    with pytest.raises(ValueError):
        share.save(report, tmp_path / "share.json")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("existing", ["share.json", "share.json.sha256"])
def test_existing_export_or_checksum_remains_untouched(tmp_path, report, existing):
    original = tmp_path / existing
    original.write_bytes(b"previous result")
    with pytest.raises(FileExistsError):
        share.save(report, tmp_path / "share.json")
    assert original.read_bytes() == b"previous result"
    assert list(tmp_path.iterdir()) == [original]
