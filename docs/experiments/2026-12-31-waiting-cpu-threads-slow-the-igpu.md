# Waiting CPU threads slow the iGPU, 2026-12-31

Question: why was a Vulkan call sometimes several times slower right after a CPU
call, and can it be avoided?

**On this laptop Numba's OpenMP threads kept running for a while after a parallel
call, and a Vulkan filter started in that window took 1.8 to 4.6 times longer.
At 4096² with 16 passes that was enough to lose to the CPU. Numba's `workqueue`
layer removed most of the delay on large grids, but made small CPU calls slower.
The package is unchanged.**

P14s on AC power, 16 threads, `stencil` 3×3 box with `out=`, one process per
setting, two sessions with the settings in opposite order. Medians in ms,
sessions a, b. [Script](../../benchmarks/wait_policy.py), raw samples
[a](../../benchmarks/results/filters/wait-policy-p14s-ac-2026-12-31-a.json),
[b](../../benchmarks/results/filters/wait-policy-p14s-ac-2026-12-31-b.json).

## Vulkan

"After CPU" is one Vulkan call straight after 0.25 s of CPU filters. The first
two columns use the default setting.

| Grid, passes | CPU | Vulkan, long run | Vulkan after CPU: default | passive | workqueue |
|---|---:|---:|---:|---:|---:|
| 512², 4 | 0.9, 0.8 | 1.6, 1.6 | 3.3, 3.3 | 3.1, 3.0 | 3.1, 3.1 |
| 1024², 4 | 2.4, 2.5 | 4.3, 4.3 | 7.9, 8.0 | 6.7, 7.3 | 7.8, 7.6 |
| 1024², 16 | 4.2, 6.0 | 5.9, 8.8 | 18.8, 20.0 | 10.5, 9.6 | 10.0, 9.9 |
| 2048², 4 | 10.2, 10.5 | 9.3, 10.6 | 24.3, 28.8 | 18.7, 15.2 | 13.2, 12.7 |
| 2048², 16 | 33.5, 33.4 | 15.0, 15.7 | 69.2, 69.7 | 73.1, 21.4 | 20.6, 22.1 |
| 4096², 4 | 39.4, 38.1 | 31.0, 30.4 | 96.9, 96.3 | 57.6, 37.1 | 37.6, 31.7 |
| 4096², 16 | 129.8, 128.9 | 53.7, 56.0 | 140.6, 155.8 | 110.4, 123.7 | 56.3, 57.0 |

- The long-run ratios at 4096² with 16 passes, 2.3-2.4x, agree with the
  [earlier comparison](2026-12-30-igpu-shared-memory-filters.md), which alternated
  CPU and Vulkan. At 1024² Vulkan does better in long runs than in that
  comparison, and the CPU still wins.
- `OMP_WAIT_POLICY=PASSIVE` helped less reliably: in some large cases the delay
  stayed. The reason is not known.

## Cost on the CPU

| Grid, passes | Back to back: default | passive | workqueue | After 20 ms: default | passive | workqueue |
|---|---:|---:|---:|---:|---:|---:|
| 512², 4 | 0.9, 0.8 | 1.2, 1.1 | 1.4, 1.4 | 1.0, 1.1 | 2.2, 2.2 | 2.9, 2.7 |
| 1024², 4 | 2.4, 2.5 | 3.0, 2.9 | 2.9, 2.9 | 2.2, 2.5 | 3.3, 4.1 | 3.9, 4.1 |
| 1024², 16 | 4.2, 6.0 | 7.1, 6.3 | 8.1, 7.7 | 4.7, 4.7 | 9.0, 9.2 | 9.5, 9.4 |
| 2048², 4 | 10.2, 10.5 | 9.5, 9.5 | 10.0, 9.6 | 10.5, 9.3 | 10.4, 10.5 | 10.3, 11.0 |
| 2048², 16 | 33.5, 33.4 | 36.5, 33.3 | 34.2, 34.2 | 33.7, 38.7 | 34.6, 34.5 | 35.1, 36.1 |
| 4096², 4 | 39.4, 38.1 | 40.4, 34.3 | 38.3, 33.7 | 36.6, 36.3 | 34.6, 34.6 | 35.5, 34.7 |
| 4096², 16 | 129.8, 128.9 | 125.0, 126.7 | 131.7, 128.8 | 124.5, 124.3 | 139.6, 125.9 | 123.5, 123.6 |

From 2048² the three settings are close. On smaller grids `passive` and
`workqueue` are slower, up to about three times after a 20 ms pause.

## Why

In a separate check with another kernel, the process used 1.4 s of CPU time during
a 0.1 s pause after a parallel call with the default setting, and none with the
other two. That check is not in the repository. How the slowdown happens (shared
power, clocks or memory) was not measured.

## What to do

- Many Vulkan calls in a row: nothing, only the first one pays.
- Large CPU and Vulkan calls mixed in one program: try
  `NUMBA_THREADING_LAYER=workqueue`, set before Python starts, and time your case.
- That layer is not safe if several Python threads run parallel Numba code at
  the same time. Profiles confirmed under another layer or wait policy are not
  used.

Open: `tune-profile` alternates CPU and Vulkan, with a check of the result between
calls that leaves the threads some time to stop. Whether this affects its
choices was not measured. One machine, one filter, Windows only.
