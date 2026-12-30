# Several stencil taps per pass on the CPU — 2026-12-30

[Status of ideas](../roadmap-next-steps-and-results.md) · [Filters](2026-12-29-filters-cpu-vs-igpu.md)

The CPU stencil kernel reads and writes the output row once per tap. The Zen 2
optimization guide (AMD 56305 rev. 3.02, section 2.6.2) gives the L1 data cache
two 256-bit loads and one store per cycle. Our own estimate from that: accumulating
several taps in registers before storing should help, by at most about 2x for data
in L1.
The bar, set before measuring: change the package only for at least 20%.

**Answer: not adopted.** With the default 16 threads the best gain was 1.14x.

## What was run

[A/B script](../../benchmarks/stencil_taps_ab.py) ·
[raw samples](../../benchmarks/results/stencil-taps/stencil-taps-p14s-ac-2026-12-30.json).
Groups of 2, 3 and 4 taps against the package kernel, alternated in one process;
sides 256 to 8192; 5, 9 and 25 taps; 1, 8 and 16 threads. AC power, "Balanced"
plan, battery charging (59-61%), Ryzen 7 PRO 4750U, Numba 0.68.1.

The prototypes were bit-identical to the package kernel in 210 cases. Compiled on
their own, their inner loops used 256-bit instructions.

## Results

Best group against the package kernel, ratio of medians:

| Case | Gain |
|---|---|
| 16 threads, any size and filter | 0.88-1.14x |
| 25 taps, 1 thread, side 2048 and up | 1.26-1.44x |
| 25 taps, 8 threads, side 4096 and 8192 | 1.25-1.27x |
| 5 taps, any size and threads | at most 1.13x |
| Side 256 | 0.79-1.01x, mostly slower |

- A second, smaller run (groups of 3 and 4; sides 256, 2048 and 8192; 9 and 25
  taps), with the fused loop no longer forced to be a separate function, gave the
  same picture. For 25 taps, 8 threads at side 8192 it gave 1.13-1.17x, not 1.27x.
  Its timings were not saved.
- The expectation was wrong at side 256, where the data fit in cache and the
  prototypes were slower. Why was not established. Per-row work outside the fused
  loop (slices, border columns) is a candidate, not verified.
- So this prototype does not show what a hand-written kernel could do; it shows
  that grouping taps this way, in Numba, does not pay off at the defaults.

## Seen on the way

With the package kernel, 16 threads looked slower than 8 in 14 of 15 cases. The
two counts had been timed in separate blocks. A
[dedicated A/B](2026-12-30-cpu-thread-counts.md) did not confirm it.
