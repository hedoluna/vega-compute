# Test coverage and GPU tests in CI, 2026-12-29

[Plan](../history/plan-and-increment-history.md) · [0.3.2 record](../releases/2026-12-29-release-0.3.2.md)

Tests and CI only: no package code changed and nothing was published to PyPI.

## Coverage, lines and branches

| Where | Before | After |
|---|---:|---:|
| P14s, GPU tests included | 83% | 93% |
| CI without a Vulkan adapter | 71% | 78% |
| CI Linux on lavapipe | not run | 93% |

## What changed

- `c23fddb` adds tests for the calibration command line, refusals of confirmed
  profiles, assembly of the full report, every matmul kernel variant on the GPU
  and both GPU benchmark commands. Numba-compiled code is invisible to coverage,
  so the kernels' Python source (`py_func`) is also run against NumPy.
- `bea91ba` to `0b1f0d3` run the whole suite on Linux CI with lavapipe and fail
  those jobs under 90%. Windows jobs are unchanged.

## Verification

- P14s: 391 passed, Ruff and Pyright clean.
- [CI on `0b1f0d3`](https://github.com/hedoluna/vega-compute/actions/runs/52542249438):
  all jobs passed. Linux, Python 3.11 and 3.13: 388 passed, 2 skipped, 93%.
  Windows: 352 passed, 1 skipped, 37 GPU tests deselected, 78%.

The first two lavapipe runs failed in tests that start new Python processes,
which did not see the software adapter. A `sitecustomize` module on an absolute
`PYTHONPATH` fixed both.

## Limits

- Lavapipe runs on the CPU. It gives no evidence about speed or the AMD driver.
- The 65% floor in `pyproject.toml` still applies to Windows CI and local runs.
