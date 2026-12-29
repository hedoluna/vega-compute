# Session log — weighted 2D filter (2026-12-28)

[Raw samples](../../benchmarks/results/filters/crossover-2d-gpu-p14s.json) from a single AC-powered P14s session. CPU: 16 threads, using the existing slope policy rather than tuning on the test data. GPU: Radeon PRO Graphics, Vulkan, wgpu 0.33.0. No thermal trace.

```sh
python -m vega_compute.stencil_gpu --output profiles/stencil.json
```

Each cell starts from a seed-42 FP32 grid in [0, 1). The nine taps each weigh 1/9. Every pass uses the preceding grid with nearest-edge extension. A warm-up precedes 12 timed rotations. Validation runs after timing against the full NumPy result. The maximum absolute error reported across all 768 timed results was zero on this device. This is not a general FP32 guarantee.

## Median milliseconds at eight passes

| Side | NumPy | CPU JIT | GPU resident | GPU roundtrip |
|---:|---:|---:|---:|---:|
| 256 | 3.862 | 1.707 | 2.770 | 11.021 |
| 512 | 45.925 | 7.476 | 6.985 | 21.551 |
| 1024 | 162.275 | 27.697 | 23.438 | 57.757 |
| 2048 | 597.599 | 98.240 | 64.798 | 96.167 |

Resident timings include a final host read but exclude the initial upload. Roundtrips include a complete upload and read at each step. Neither measures bare shader execution. CPU timings include output allocation per pass. The small lead at 2048² for four resident passes (53.319 versus 53.809 ms) calls for replication before setting any dispatch rule.

## Correctness checks

The initial attempt overwrote the input between repetitions, transposed asymmetric offsets, and submitted duplicate roundtrip dispatches. Those runs were discarded. A rectangular-grid test alternates resident and roundtrip calls with different inputs and checks repeated odd and even depths. The published filter is a normalized box average, not the amplifying signed weights used while debugging.

Linux monitoring was exercised on Ubuntu 24.04 under WSL. References: [proc_stat(5)](https://man7.org/linux/man-pages/man5/proc_stat.5.html) and [Linux power supply class](https://docs.kernel.org/power/power_supply_class.html).
