"""The Linux measurement runner: power and adapter guards, command list."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_harness = Path(__file__).parents[1] / "benchmarks/linux_suite.py"
if not _harness.parent.is_dir():  # the source distribution ships no benchmarks
    pytest.skip("needs the repository's benchmarks/", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("linux_suite", _harness)
assert _spec is not None and _spec.loader is not None
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)


def _supply(root, name, kind, online=None):
    folder = root / name
    folder.mkdir()
    (folder / "type").write_text(kind + "\n")
    if online is not None:
        (folder / "online").write_text(online + "\n")


@pytest.mark.parametrize(("online", "expected"), [("1", True), ("0", False)])
def test_power_is_read_from_the_mains_supply(tmp_path, online, expected):
    _supply(tmp_path, "BAT0", "Battery")
    _supply(tmp_path, "AC", "Mains", online)

    assert suite.on_ac(tmp_path) is expected


def test_unknown_power_counts_as_battery(tmp_path):
    assert suite.on_ac(tmp_path) is False
    assert suite.on_ac(tmp_path / "missing") is False


@pytest.mark.parametrize(
    "info",
    [
        {"adapter_type": "CPU", "backend_type": "Vulkan", "device": "llvmpipe"},
        {"adapter_type": "IntegratedGPU", "backend_type": "OpenGL", "device": "AMD"},
    ],
)
def test_software_or_non_vulkan_adapters_are_refused(info):
    with pytest.raises(RuntimeError, match="Vulkan"):
        suite.require_gpu(info)


def test_the_integrated_gpu_is_accepted():
    suite.require_gpu(
        {"adapter_type": "IntegratedGPU", "backend_type": "Vulkan", "device": "AMD"}
    )


def test_every_script_command_points_to_an_existing_file(tmp_path):
    commands = suite.commands(tmp_path, None, None)

    scripts = [Path(argv[1]) for _, argv in commands if argv[1].endswith(".py")]
    assert len(scripts) == 6
    assert all(script.is_file() for script in scripts)
    assert all(argv[0] == sys.executable for _, argv in commands)
    assert not any("llama" in name for name, _ in commands)


def test_llama_runs_cpu_then_gpu_then_cpu_again(tmp_path):
    commands = suite.commands(tmp_path, tmp_path / "llama", tmp_path / "model.gguf")

    llama = [(name, argv) for name, argv in commands if name.startswith("llama")]
    assert [name for name, _ in llama] == ["llama-cpu-1", "llama-gpu", "llama-cpu-2"]
    assert "-ngl" in llama[1][1] and "99" in llama[1][1]
    assert llama[0][1][llama[0][1].index("-ngl") + 1] == "0"


def test_a_failing_command_is_recorded_and_the_rest_still_runs(tmp_path):
    commands = [
        ("bad", [sys.executable, "-c", "raise SystemExit(3)"]),
        ("good", [sys.executable, "-c", "print('done')"]),
    ]

    results = suite.run_all(commands, tmp_path, is_on_ac=lambda: True)

    assert [r["exit_code"] for r in results] == [3, 0]
    assert (tmp_path / "good.log").read_text().strip() == "done"
    assert json.loads((tmp_path / "runs.json").read_text()) == results


def test_nothing_is_measured_after_the_charger_is_unplugged(tmp_path):
    with pytest.raises(RuntimeError, match="AC"):
        suite.run_all(
            [("any", [sys.executable, "-c", ""])], tmp_path, is_on_ac=lambda: False
        )
    assert not (tmp_path / "any.log").exists()
