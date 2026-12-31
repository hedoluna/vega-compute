# CPU and iGPU at the same time, and the block bootstrap, 2026-12-31

Question: can the CPU and the integrated GPU get more done together?

**Not by splitting one filter: at best 1.06 times the faster of the two alone,
often less. Yes with two different jobs, when the CPU one uses a single thread:
1.7-1.8 times faster than one after the other.**

P14s on AC power, two sessions (a, b). [Script](../../benchmarks/cpu_gpu_together.py),
raw samples [a](../../benchmarks/results/together/cpu-gpu-together-p14s-ac-2026-12-31-a.json), [b](../../benchmarks/results/together/cpu-gpu-together-p14s-ac-2026-12-31-b.json).

## One filter, shared

Both devices repeated the same 4096² 3×3 filter in two processes during the same
time window, without exchanging data. A program that splits one filter also has to
copy borders and wait, so this is an upper limit. Combined speed divided by the
best single device at any thread count, sessions a, b:

| CPU threads | 4 passes | 16 passes |
|---:|---:|---:|
| 2 | 0.83, 1.06 | 0.96, 0.95 |
| 4 | 0.95, 1.04 | 0.90, 0.75 |
| 8 | 1.05, 0.97 | 0.68, 0.64 |
| 16 | 0.97, 0.99 | 0.59, 0.54 |

Below 1, working together is slower. With 16 passes the more CPU threads, the
worse. The two devices share memory and power; which one is the limit was not
measured. No splitting code was written.

## Two different jobs

In one Python process, 16 Vulkan filters (4096², 16 passes) and 20 block bootstraps
on one CPU thread, chosen to last about the same: 1.70 s in turn, 0.94 s together (1.81x) and 1.72 s in turn, 0.99 s together (1.73x). Two equal jobs cannot
exceed 2x. The CPU job must release Python's global lock, as `bootstrap_indices`
does; the parallel kernels of this package do not.

## Block bootstrap

`bootstrap_indices` replaces a Python loop over a NumPy generator. Same seed, same
indices, and the generator ends in the same state. Synthetic series of 2,520 values,
mean block 20, medians of 6. [Script](../../benchmarks/bootstrap_ab.py),
[raw samples](../../benchmarks/results/bootstrap/bootstrap-p14s-ac-2026-12-31.json).

| Paths × length | Use | Loop | Compiled | Ratio |
|---|---|---:|---:|---:|
| 10,000 × 126 | indices only | 532 ms | 12.5 ms | 43x |
| 10,000 × 126 | to percentiles | 479 ms | 21.3 ms | 22x |
| 2,000 × 2,520 | indices only | 1624 ms | 40.7 ms | 40x |
| 2,000 × 2,520 | to percentiles | 1665 ms | 73.9 ms | 23x |

Sharing 32 bootstraps (2,000 × 2,520) among Python threads, each with its own
generator, sessions a, b:

| Python threads | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Speed | 1.0, 1.0x | 1.8, 1.9x | 3.1, 4.0x | 4.6, 5.2x | 6.2, 6.1x |

One machine, Windows only.
