"""GPU-resident crossover: when the shader beats the CPU chain."""

import pytest

from vega_compute.crossover import crossover_per_size, medians_ns, validate_grid


def sample(median_ns):
    return {"median_ns": median_ns}


def test_medians_ns_extracts_runner():
    cell = {"numpy": sample(100), "gpu_batched": sample(40), "cpu_jit": sample(80)}
    assert medians_ns(cell, "gpu_batched") == 40


def test_medians_ns_rejects_missing_runner():
    with pytest.raises(ValueError, match="missing"):
        medians_ns({"numpy": sample(100)}, "gpu_batched")


def test_validate_grid_rejects_unordered_steps():
    with pytest.raises(ValueError, match="ascending"):
        validate_grid({1048576: {8: {}, 4: {}}})


def test_crossover_reports_first_win():
    results = {
        1048576: {
            1: {
                "cpu_jit": sample(500),
                "gpu_batched": sample(600),
                "numpy": sample(900),
            },
            2: {
                "cpu_jit": sample(900),
                "gpu_batched": sample(950),
                "numpy": sample(1600),
            },
            4: {
                "cpu_jit": sample(1700),
                "gpu_batched": sample(1650),
                "numpy": sample(3100),
            },
        }
    }
    crossover = crossover_per_size(results)
    assert crossover[1048576] == {"vs_cpu_jit": 4, "vs_numpy": 1}


def test_crossover_handles_never_winning():
    results = {
        262144: {
            1: {
                "cpu_jit": sample(100),
                "gpu_batched": sample(400),
                "numpy": sample(200),
            },
            2: {
                "cpu_jit": sample(200),
                "gpu_batched": sample(700),
                "numpy": sample(400),
            },
        }
    }
    crossover = crossover_per_size(results)
    assert crossover[262144] == {"vs_cpu_jit": None, "vs_numpy": None}


def test_crossover_runner_names_are_selectable():
    results = {
        4096: {
            1: {
                "cpu_stencil": sample(300),
                "gpu_resident": sample(500),
                "numpy": sample(600),
            },
            2: {
                "cpu_stencil": sample(600),
                "gpu_resident": sample(550),
                "numpy": sample(1200),
            },
        }
    }
    crossover = crossover_per_size(
        results, gpu_runner="gpu_resident", cpu_runner="cpu_stencil"
    )
    assert crossover[4096] == {"vs_cpu_jit": 2, "vs_numpy": 1}
