# CPU filters in cache tiles, direct writes, cheaper calls, 2026-12-31

Question: after reading AMD's Zen 2 optimization guide (56305, sections 2.6, 2.13
and 2.14), what still slows the CPU kernels?

**Mostly memory. Repeated 3×3 filters on grids from 2048² up are now 2.6 to 4.3
times faster, with results identical bit for bit, and the CPU beats the iGPU in
every case compared, including those the iGPU used to win.** Slope from 2048² up
gains 1.1-1.7x. In the package, not released.

## What changed

- **Tiles.** One pass at a time reads the whole grid from RAM for every pass.
  Now each thread runs up to 16 passes on one tile, keeping only the last few
  rows of each pass, sized for half of the 512 KiB L2 cache.
  An [earlier trial](2026-12-29-filters-temporal-blocking.md) with whole-width
  bands gained less and lost at 8192².
- **Direct writes.** A normal store first reads the line it overwrites. For
  outputs of 8 MiB or more, slope, chain and filters skip that read.
- **Cheaper calls.** Looking for the settings files took much of a small call.
  They are still checked every time, with less work.
- **A bug fixed.** The slope kernel was compiled again in every new Python
  process, although it asked for Numba's disk cache: it captured compiled
  functions in a closure, which changes the cache key each time.

## Before and after

P14s on AC power, public functions with default threads, new output each time.
Each version in its own processes, two rounds per session, two sessions. Times:
session a, medians in ms. Ratios: lowest and highest of the four rounds.
[Script](../../benchmarks/cpu_memory_ab.py), raw samples
[a](../../benchmarks/results/filters/cpu-memory-ab-p14s-ac-2026-12-31-a.json),
[b](../../benchmarks/results/filters/cpu-memory-ab-p14s-ac-2026-12-31-b.json).

| Job | Before | After | Ratio |
|---|---:|---:|---:|
| Filter 3×3, 64², 1 pass | 0.20 | 0.12 | 1.65-1.77x |
| Filter 3×3, 64², 16 passes | 0.40 | 0.36 | 1.07-1.14x |
| Filter 3×3, 512², 1 pass | 0.64 | 0.55 | 1.06-1.19x |
| Filter 3×3, 512², 16 passes | 1.88 | 1.11 | 1.64-1.78x |
| Filter 3×3, 1024², 1 pass | 1.45 | 1.30 | 1.02-1.45x |
| Filter 3×3, 1024², 16 passes | 4.89 | 3.69 | 1.32-1.85x |
| Filter 3×3, 2048², 1 pass | 3.89 | 3.24 | 1.13-1.39x |
| Filter 3×3, 2048², 4 passes | 11.6 | 3.61 | 2.59-3.53x |
| Filter 3×3, 2048², 16 passes | 34.9 | 9.13 | 3.70-4.33x |
| Filter 3×3, 4096², 1 pass | 14.0 | 11.1 | 1.20-1.60x |
| Filter 3×3, 4096², 4 passes | 44.3 | 15.1 | 2.74-3.53x |
| Filter 3×3, 4096², 16 passes | 141.8 | 34.6 | 3.92-4.18x |
| Filter 3×3, 8192², 16 passes | 536.6 | 139.8 | 3.55-4.04x |
| Filter, 5 taps, 2048², 16 passes | 33.3 | 8.19 | 3.87-7.47x |
| Filter 5×5, 2048², 16 passes | 37.8 | 20.7 | 1.75-3.09x |
| Slope, 64² | 0.17 | 0.10 | 1.16-1.77x |
| Slope, 512² | 0.64 | 0.54 | 0.92-1.28x |
| Slope, 1024² | 1.43 | 1.30 | 0.95-1.10x |
| Slope, 2048² | 5.26 | 3.30 | 1.29-1.62x |
| Slope, 4096² | 18.2 | 12.2 | 1.14-1.55x |
| Slope, 8192² | 70.7 | 45.7 | 1.43-1.68x |
| Chain, 2^16 elements | 0.06 | 0.04 | 1.77-1.89x |
| Chain, 2^20 elements | 1.19 | 1.06 | 1.04-1.20x |
| Chain, 2^21 elements | 2.06 | 1.65 | 1.08-1.28x |
| Chain, 2^23 elements | 6.95 | 5.54 | 0.94-1.26x |
| Chain, 2^24 elements | 13.4 | 10.5 | 1.04-1.30x |

Small calls gain from the settings lookup, not from the kernels. Slope at
512-1024 is about even; its kernel alone, timed with a reused output, is
0.007-0.02 ms slower.

## Against the iGPU

`stencil`, 3×3 box, CPU and Vulkan timed separately, medians in ms, sessions a, b.
[Script](../../benchmarks/tiles_vs_igpu.py), raw samples
[a](../../benchmarks/results/filters/cpu-tiles-vs-igpu-p14s-ac-2026-12-31-a.json),
[b](../../benchmarks/results/filters/cpu-tiles-vs-igpu-p14s-ac-2026-12-31-b.json).

| Grid, passes | CPU | Vulkan | Vulkan / CPU |
|---|---:|---:|---:|
| 1024², 16 | 2.7, 3.2 | 7.4, 6.7 | 2.7x, 2.1x |
| 2048², 16 | 10.8, 8.1 | 17.9, 18.2 | 1.7x, 2.2x |
| 4096², 4 | 16.2, 11.6 | 39.9, 38.2 | 2.5x, 3.3x |
| 4096², 16 | 49.4, 32.7 | 65.6, 60.9 | 1.3x, 1.9x |
| 4096², 64 | 114.0, 115.7 | 150.9, 150.3 | 1.3x, 1.3x |
| 8192², 16 | 165.3, 134.0 | 239.8, 245.3 | 1.5x, 1.8x |

The advantage shrinks with 64 passes. Profiles confirmed with `tune-profile`
compared the old CPU kernel, so they no longer apply: run it again.

## Cost

The first filter call after installing compiles for about 5 s instead of 1; later
processes load it from disk. The first slope call in a process went from about
1.9 to 0.55 s once cached. Single runs, 50×50 grid.

## Not checked

- Speed on Linux or on other processors: tile size and the 8 MiB limit come from
  this laptop.
- Filters with offsets beyond 4 cells keep the previous kernel.
