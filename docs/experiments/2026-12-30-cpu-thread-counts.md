# CPU thread count for stencil and slope — 2026-12-30

[Status of ideas](../roadmap-next-steps-and-results.md) · [Taps trial](2026-12-30-stencil-taps-per-pass.md)

Question: should the default of 16 threads change, after 8 looked faster while
measuring something else? The bar: at least 20% in both sessions.

**Answer: the default stays.** No count beats 16 by that much across the board.

## What was run

[A/B script](../../benchmarks/threads_ab.py) · raw samples
[session a](../../benchmarks/results/threads/threads-ab-p14s-ac-2026-12-30-a.json),
[session b](../../benchmarks/results/threads/threads-ab-p14s-ac-2026-12-30-b.json)
(reversed order). 4, 6, 8, 12 and 16 threads; 5, 9 and 25 taps and slope; sides
256 to 8192. Alternated blocks of calls, each after a 0.3 s pause, the first two
calls discarded. OpenMP layer, AC power, battery charging (71-78%), Ryzen 7 PRO
4750U.

## Results

Ratio of median times, 16 threads over N; above 1 means N is faster. Geometric
mean and range over both sessions, with and without the side 256 figures of
session a (see below).

| N, kernel | All figures | Without session a at 256 |
|---|---|---|
| 8, stencil | 1.09 (0.82-1.44) | 1.06 (0.82-1.25) |
| 8, slope | 0.93 (0.68-2.96) | 0.82 (0.68-1.10) |
| 12, stencil | 1.09 (0.88-1.85) | 1.07 (0.88-1.22) |
| 12, slope | 1.04 (0.88-1.68) | 0.99 (0.88-1.28) |

- 8 threads passed the bar in both sessions in 2 of 20 cases: 5 taps at sides 256
  and 8192.
- For slope at sides 4096 and 8192, 8 threads were slower in both sessions
  (0.72 and 0.68; 0.73 and 0.87). At the smaller sides the two sessions disagreed.
- 4, 6 and 12 threads passed the bar in no case.

## Unexplained

In session a, at side 256, the 25-tap filter and slope took milliseconds: 3.5 and
4.5 ms with 16 threads, 2.5 and 1.5 ms with 8, against about 0.08 and 0.07 ms with
16 threads in session b. The cause was not looked for, so the side 256 figures of
that session are not reliable.
