# Faster slope kernel, 2026-12-29

[Plan](../history/plan-and-increment-history.md) · [0.3.2 record](../releases/2026-12-29-release-0.3.2.md)

Released in [0.3.3](../releases/2026-12-29-release-0.3.3.md). Later work:
[vectorized arctangent and `out=`](2026-12-30-slope-vectorized-arctangent.md).

## Change

The `fused_slope` kernel handles the two edge columns apart and runs the
interior columns over row slices, with no border test per element. The central
difference divisor is now computed in FP32; before, `2 * h` promoted it to FP64.

## Measurements

P14s on AC power, 16 threads, previous kernel (`38ff6ac`) and new one
alternated in one process, 100 repetitions each. Medians in ms.
[Script](../../benchmarks/slope_ab.py), raw samples:
[a](../../benchmarks/results/slope/slope-ab-p14s-ac-2026-12-29-a.json),
[b](../../benchmarks/results/slope/slope-ab-p14s-ac-2026-12-29-b.json).

| Grid | Session a | Session b |
|---|---:|---:|
| 512² | 0.58 → 0.48 (1.21×) | 0.61 → 0.52 (1.18×) |
| 1024² | 2.20 → 1.46 (1.51×) | 2.27 → 1.47 (1.55×) |
| 2048² | 7.65 → 5.81 (1.32×) | 8.13 → 5.94 (1.37×) |
| 4096² | 29.80 → 22.64 (1.32×) | 35.89 → 23.63 (1.52×) |

Separate before and after runs of `vega_compute.compare` were too variable to
give a ratio and were discarded.

A prototype that multiplied by reciprocals reached 1.8 to 1.9 times. The kernel
keeps the divisions; that this explains the difference has not been verified.

## Verification

- New tests require every result within 4 FP32 ULP of the `numpy.gradient`
  chain, on narrow shapes, several cell sizes (including zero, infinity and
  NaN) and non-finite samples. They passed on both the old and the new kernel.
  Arctangent implementations differ, so neither is bit-identical to NumPy.
- Results can differ from 0.3.2 in the last digits.
- P14s: 427 passed including the GPU tests, Ruff and Pyright clean.

Slope profiles confirmed with `tune-profile` were measured against the old
kernel and should be searched again.
