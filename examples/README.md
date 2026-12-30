# Examples

Run any of them with `python examples/<name>.py`. They use synthetic data and
write no files.

| Script | Shows | Needs |
|---|---|---|
| `time_your_function.py` | Compare your function against a reference | NumPy only |
| `matrix_product.py` | Matrix product with a measured CPU/GPU choice | NumPy only |
| `repeated_filter.py` | Repeated 2D filter on NumPy, CPU and GPU | `jit`; `vulkan` for the GPU |
| `terrain_slope.py` | Slope of a terrain model | `jit` |
