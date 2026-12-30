# Vega Compute

[![CI](https://github.com/hedoluna/vega-compute/actions/workflows/ci.yml/badge.svg)](https://github.com/hedoluna/vega-compute/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/vega-compute.svg)](https://pypi.org/project/vega-compute/)

Find out whether your CPU or your GPU is faster for a job, on your own machine.
Vega Compute is a NumPy-first library with a few compiled kernels (1D chains,
terrain slope, weighted 2D filters, matrix multiplication) and tools that
measure them instead of assuming.

## Check your machine

In a virtual environment, with Python 3.11 or newer:

```sh
python -m pip install "vega-compute[jit,vulkan,compare]"
python -m vega_compute doctor
python -m vega_compute report --quick
```

`doctor` lists what was found: packages, CPU limits, the Vulkan adapter, power
and saved profiles. `report` runs the comparisons and writes `report.md`,
`report.html` and `report.json` under `profiles/`. Plug in the power supply and
close other heavy programs first.

With plain `pip install vega-compute` both commands still work, with NumPy
results only and a note on what is missing.

## Use it

Time your own functions against a reference. Results are checked for equality
within a tolerance before the timings mean anything:

```python
import numpy as np
from vega_compute import benchmark

x = np.arange(4096, dtype=np.float32)
result = benchmark(
    {"numpy": lambda v: v * v, "candidate": lambda v: np.square(v)},
    args=(x,),
    reference="numpy",
    repetitions=24,
    workload_id="square-f32-4096-v1",
)
result.save("square.json")  # refuses to overwrite
```

Repeated 2D filters (needs `jit`; offsets are row, column):

```python
import numpy as np
from vega_compute import stencil

grid = np.random.default_rng(42).random((512, 512), dtype=np.float32)
offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
weights = np.full(9, 1 / 9, dtype=np.float32)
smooth = stencil(grid, offsets, weights, steps=8, backend="cpu")
```

Terrain slope (needs `jit`):

```python
import numpy as np
from vega_compute import fused_slope

dem = np.random.default_rng(42).random((512, 512), dtype=np.float32)
slope = fused_slope(dem, 10.0)  # second argument: cell size
```

Complete scripts are in [examples](https://github.com/hedoluna/vega-compute/tree/main/examples).

## Share your results

Everything here was measured on one laptop. If you run it on yours,
[send the results](https://github.com/hedoluna/vega-compute/issues/new?template=measurements.yml):
the form explains which file to attach and what it contains.

## When not to use it

- **You already use a library that does the job.** For box filters, OpenCV was
  close: faster than our kernel in the smallest single-pass case, somewhat
  slower in the others, in single runs. That is no reason to switch.
- **You expect the integrated GPU to win.** On my laptop it usually did not.
- **You want to run language models.** Use a tool such as llama.cpp.

## What I measured

On one laptop (ThinkPad P14s Gen 1, Ryzen 7 PRO 4750U, integrated Radeon Vega,
Windows). Your numbers will differ, which is why the tools exist.

| Job | Outcome | Details |
|---|---|---|
| Repeated 2D filters | CPU faster up to 1024×1024. With 16 passes from 4096×4096 the iGPU is about twice as fast, with the code on `main`; in 0.3.4 the CPU still wins there | [record](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-30-igpu-shared-memory-filters.md) |
| Element-wise chains on data in RAM | iGPU loses once transfers count | [reference](https://github.com/hedoluna/vega-compute/blob/main/docs/reference.md) |
| FFT on the iGPU | At best on par with the CPU | [record](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-29-fft-igpu-vs-cpu.md) |
| A 1.5B language model | Faster on the CPU than on the iGPU, on AC | [why](https://github.com/hedoluna/vega-compute/blob/main/docs/why-this-project-exists.md) |

## Install

```sh
python -m pip install vega-compute            # NumPy only
python -m pip install "vega-compute[jit]"     # compiled CPU kernels
python -m pip install "vega-compute[jit,vulkan]"  # plus GPU paths
python -m vega_compute.calibrate              # pick thread counts (needs jit)
```

Tested in CI on Windows and Linux. The GPU paths need a hardware Vulkan adapter.

On Windows, upgrade from 0.2.0 or 0.3.0: they had a
[security flaw](https://github.com/hedoluna/vega-compute/security/advisories/GHSA-9qqv-2c79-p3xv).

## More

- [Reference](https://github.com/hedoluna/vega-compute/blob/main/docs/reference.md): all commands, diagnostics, limits, changes by version
- [Why this project exists](https://github.com/hedoluna/vega-compute/blob/main/docs/why-this-project-exists.md)
- [What is next, what worked and what did not](https://github.com/hedoluna/vega-compute/blob/main/docs/roadmap-next-steps-and-results.md)
- [fft](https://github.com/hedoluna/fft): FFT benchmarks in Java (open project)

MIT licensed.
