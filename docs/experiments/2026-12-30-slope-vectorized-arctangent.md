# Slope with a vectorized arctangent — 2026-12-30

[Previous slope work](2026-12-29-slope-kernel-speedup.md) · [Roadmap](../roadmap-next-steps-and-results.md)

**Result: a polynomial arctangent replaces the scalar one, and calls accept an
output grid to reuse. In the package, not released yet.** Complete `fused_slope`
calls are 1.16 to 1.45 times faster (the kernel alone 1.5 to 3.7 times); reusing
the output grid makes them 2.3 to 5.2 times faster again. Results can differ from
0.3.4 in the last digits.

## Complete calls

P14s on AC power, 16 threads, 0.3.4 and the new code alternated in one process,
medians in ms. [Script](../../benchmarks/slope_ab.py) with revision `84010c9`.

| Grid | Session a | Session b |
|---|---:|---:|
| 512² | 0.53 → 0.46 (1.16×) | 0.57 → 0.49 (1.18×) |
| 1024² | 1.59 → 1.16 (1.37×) | 1.90 → 1.31 (1.45×) |
| 2048² | 7.12 → 5.39 (1.32×) | 6.57 → 4.97 (1.32×) |
| 4096² | 24.69 → 19.34 (1.28×) | 24.99 → 19.44 (1.29×) |

Raw samples: [a](../../benchmarks/results/slope/slope-integrated-p14s-ac-2026-12-30-a.json),
[b](../../benchmarks/results/slope/slope-integrated-p14s-ac-2026-12-30-b.json).

### After the accuracy fix

The first version (`b6cae5b`) added 45 or 90 degrees in radians and converted
afterwards, with errors up to 3 ULP. On the Linux CI, one comparison with the NumPy
chain then differed by 5 ULP, over the test limit of 4. Adding them in degrees
brings the maximum to 2 ULP. One session, same method, medians in ms:

| Grid | 0.3.4 → fixed | First version → fixed |
|---|---:|---:|
| 512² | 0.52 → 0.44 (1.18×) | 0.42 → 0.42 (1.00×) |
| 1024² | 1.39 → 1.20 (1.16×) | 1.15 → 1.12 (1.03×) |
| 2048² | 5.84 → 4.77 (1.23×) | 4.80 → 4.88 (0.98×) |
| 4096² | 23.22 → 18.63 (1.25×) | 18.53 → 18.44 (1.00×) |

Raw samples: [0.3.4](../../benchmarks/results/slope/slope-degrees-vs-0.3.4-p14s-ac-2026-12-30.json),
[first version](../../benchmarks/results/slope/slope-degrees-vs-first-p14s-ac-2026-12-30.json). The other timings on
this page were taken with the first version.

## Reusing the output grid

Most of the remaining time went into creating the output grid, so `fused_slope`,
`fused_stencil` and `stencil` now accept `out=`, a grid to write to. Without `out=`
→ with it, one pass, 16 threads, medians in ms.
[Script](../../benchmarks/output_allocation.py).

| Grid | Slope, a | Slope, b | 3×3 filter, a | 3×3 filter, b |
|---|---:|---:|---:|---:|
| 512² | 0.42 → 0.08 (5.2×) | 0.58 → 0.17 (3.4×) | 0.44 → 0.09 (5.1×) | 0.61 → 0.19 (3.2×) |
| 1024² | 1.50 → 0.46 (3.3×) | 1.46 → 0.58 (2.5×) | 1.57 → 0.48 (3.3×) | 1.57 → 0.62 (2.5×) |
| 2048² | 5.06 → 2.06 (2.5×) | 6.12 → 2.36 (2.6×) | 4.88 → 2.04 (2.4×) | 4.57 → 2.43 (1.9×) |
| 4096² | 20.60 → 8.80 (2.3×) | 20.53 → 8.91 (2.3×) | 18.80 → 8.85 (2.1×) | 18.01 → 8.93 (2.0×) |

Raw samples: [a](../../benchmarks/results/slope/output-allocation-p14s-ac-2026-12-30-a.json),
[b](../../benchmarks/results/slope/output-allocation-p14s-ac-2026-12-30-b.json); they
also hold the bare kernels and the cost of creating a grid and writing once per
page. With several passes the CPU still creates one working grid per call; that
case was not timed. NumPy and Vulkan results are copied into `out`.

## Kernel alone

Output grid already allocated, 0.3.4 kernel and prototype alternated in one
process, medians in ms. [Script](../../benchmarks/slope_atan_ab.py).

| Threads, grid | Session a | Session b (reverse order) |
|---|---:|---:|
| 16, 512² | 0.18 → 0.05 (3.38×) | 0.34 → 0.09 (3.66×) |
| 16, 1024² | 0.69 → 0.19 (3.55×) | 1.37 → 0.39 (3.52×) |
| 16, 2048² | 3.02 → 2.03 (1.49×) | 4.67 → 2.25 (2.07×) |
| 16, 4096² | 12.35 → 7.79 (1.59×) | 14.96 → 8.48 (1.76×) |
| 16, 8192² | 48.90 → 31.05 (1.57×) | 49.35 → 31.63 (1.56×) |
| 1, 512² | 1.39 → 0.34 (4.06×) | 1.31 → 0.33 (4.00×) |
| 1, 1024² | 5.35 → 1.30 (4.11×) | 5.57 → 1.41 (3.96×) |
| 1, 2048² | 23.03 → 5.16 (4.46×) | 24.94 → 5.94 (4.20×) |
| 1, 4096² | 95.62 → 22.22 (4.30×) | 88.00 → 21.37 (4.12×) |
| 1, 8192² | 339.08 → 77.20 (4.39×) | 335.94 → 76.85 (4.37×) |

Raw samples: [a](../../benchmarks/results/slope/slope-atan-p14s-ac-2026-12-30-a.json),
[b](../../benchmarks/results/slope/slope-atan-p14s-ac-2026-12-30-b.json).

- With 16 threads and sides from 2048, removing the arctangent altogether is
  barely faster than the polynomial: little is left to gain in the arithmetic.
- Replacing divisions with reciprocals, in a preliminary run not kept, gave at
  most 1.07× with the current arctangent. It does not explain the 1.8-1.9× of the
  reciprocal prototype of 2026-12-29.

## Accuracy

Arctangent to degrees, every finite non-negative FP32 input, against FP64:

| ULP error | 0 | 1 | 2 | 3 | more |
|---|---:|---:|---:|---:|---:|
| 0.3.4 | 1,924,917,040 | 222,540,689 | 25,919 | 0 | 0 |
| Polynomial, first version | 1,874,495,965 | 271,704,045 | 1,245,364 | 38,274 | 0 |
| Polynomial, fixed | 1,976,338,482 | 170,969,294 | 175,872 | 0 | 0 |

The 47 tests selected with `-k slope`, including the 4 ULP limit on the whole
chain, passed on Windows with the first version in place of the package kernel. The package has a new
test on 200,000 random inputs of the arctangent.
