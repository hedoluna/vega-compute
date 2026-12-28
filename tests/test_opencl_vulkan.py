"""Hardware integration test for full-transfer OpenCL/Vulkan SAXPY."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

pytest.importorskip("pyopencl")

_harness = Path(__file__).parents[1] / "benchmarks/opencl_vulkan.py"
if not _harness.exists():  # the source distribution ships tests without benchmarks
    pytest.skip("needs the repository's benchmarks/", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("opencl_vulkan_benchmark", _harness)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def test_full_transfer_paths_return_the_complete_result():
    report = _module.run_case(4096, reps=14, reverse=False, include_transfers=True)

    expected = {
        "numpy",
        "opencl_copy",
        "opencl_mapped",
        "opencl_copy_full",
        "opencl_mapped_full",
        "vulkan",
        "vulkan_full",
    }
    assert set(report["order"]) == expected
    assert set(report["runners"]) == expected
    assert all(len(run["samples_ns"]) == 14 for run in report["runners"].values())
    assert all(run["max_abs_error"] == 0 for run in report["runners"].values())


def test_fresh_process_paths_include_full_input_and_output():
    report = _module.run_process_case(1024, reps=6, reverse=False)

    assert set(report["order"]) == {"numpy_process", "opencl_process", "vulkan_process"}
    assert all(len(run["samples_ns"]) == 6 for run in report["runners"].values())
    assert all(run["max_abs_error"] == 0 for run in report["runners"].values())
