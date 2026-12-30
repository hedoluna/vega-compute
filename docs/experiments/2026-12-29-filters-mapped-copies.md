# Mapped staging buffers for the GPU filter — 2026-12-29

[Repeated filters](2026-12-29-filters-cpu-vs-igpu.md) · [Next steps](../roadmap-next-steps-and-results.md)

> Mapped copies are now in the package, together with
> [tiled passes](2026-12-30-igpu-shared-memory-filters.md). This is the earlier trial.

Question: does moving data through persistent mapped buffers, instead of
`write_buffer` and `read_buffer`, speed up the package's GPU filter?

**Answer: not up to 1024². From 2048² up it often did, by up to about 2 times.
The CPU kernel was still faster in every case. Not integrated.**

## Method

[`benchmarks/stencil_mapped.py`](../../benchmarks/stencil_mapped.py): the package
shader, 3×3 box filter, FP32, AC power, Ryzen 7 PRO 4750U. Cases alternated in
one process, medians of 11 runs, two rounds. Output was bit-identical to the
current GPU path.

Milliseconds, range of the two medians:

| Grid, passes | iGPU now | iGPU, mapped | Package CPU | `cv2.filter2D` |
|---|---:|---:|---:|---:|
| 512², 1 | 3.2–3.2 | 3.38–3.5 | 1.12–1.3 | 0.778–0.788 |
| 512², 4 | 5.36–5.38 | 5.36–5.51 | 1.9–1.95 | 1.92–1.99 |
| 512², 16 | 13.5–13.5 | 13.4–13.5 | 2.71–3.03 | 5.3–5.56 |
| 1024², 1 | 7.88–8.31 | 8.21–8.57 | 1.98–2.07 | 1.71–1.85 |
| 1024², 4 | 15.8–16.5 | 15.8–16.2 | 3.83–4.18 | 4.34–4.72 |
| 1024², 16 | 46.2–46.3 | 45.2–45.9 | 6.57–6.77 | 11.1–11.6 |
| 2048², 1 | 25.6–26.3 | 26.3–26.7 | 4.11–4.92 | 7–7.03 |
| 2048², 4 | 58.4–58.5 | 46.2–55.5 | 12.8–13.3 | 18.3–19.6 |
| 2048², 16 | 105–116 | 48.3–68.1 | 38.4–40.2 | 53.5–55.1 |
| 4096², 1 | 92.9–96.5 | 57–84.6 | 14.7–15.8 | 22.9–24 |
| 4096², 4 | 140–149 | 75.1–78.5 | 46.1–46.6 | 66.6–69.4 |
| 4096², 16 | 225–237 | 182–184 | 142–143 | 173–179 |
| 8192², 1 | 288–367 | 163–212 | 57–57.9 | 86.8–94.5 |
| 8192², 4 | 479–513 | 299–359 | 184–190 | 258–259 |
| 8192², 16 | 942–990 | 762–798 | 596–596 | 716–726 |

Raw samples: `mapped-p14s-ac-2026-12-29-run*.json` in
[`benchmarks/results/filters/`](../../benchmarks/results/filters).

## Limits

- Only the 3×3 box filter. SAXPY chains and matrix multiplication use the same
  copy calls and were not measured.
