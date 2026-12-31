# Reusing the memory of freed results — 2026-12-31

Question: in a first comparison, the same calls on the same laptop were 5 to 8 times faster on Linux
(Ubuntu 24.04 in WSL2) than on Windows for 512² grids. Why, and can Windows
catch up?

**Creating the output grid was the difference. Keeping freed blocks for the next
result makes one-pass filters and slope 1.7 to 5 times faster on Windows from
512² to 4096², and chains from 2^20 elements 1.2 to 1.7 times, with identical
results.** In the package since 0.3.7.

## Cause

Creating and first writing a 512² FP32 grid took 0.259 ms on Windows and
0.018 ms on Linux; writing to a grid already in use took 0.016 and 0.017 ms. An
empty parallel loop took under 0.01 ms on both, so starting threads was not the
cause. Up to 576 KiB a new grid was cheap on Windows; at 1 MiB it cost 260 µs
against 19 µs for a reused one.

## What changed

`recycled.py` keeps the last two freed blocks between 512 KiB and 64 MiB, so at
most 128 MiB stay allocated. A block is used again only when no array, view or
buffer refers to it. Slope, filters (CPU and Vulkan) and chains use it when
`out=` is not given. Results no longer own their data (`flags.owndata` is
false), so `ndarray.resize` in place is refused: use `np.resize` or a copy.

## Measurements

Complete public calls, before (`7206d55`) and after, from
`benchmarks/cpu_memory_ab.py`. Windows: medians of two sessions of two rounds,
on AC; the last column is the range of the four ratios.

| Case | Windows before, ms | after, ms | Ratio | Linux ratio |
|---|---:|---:|---:|---:|
| Filter 3×3, 512², 1 pass | 0.687 | 0.205 | 2.21-4.95x | 0.87-3.22x |
| Filter 3×3, 1024², 1 | 1.46 | 0.513 | 1.94-4.30x | 0.71-1.04x |
| Filter 3×3, 1024², 16 | 3.64 | 3.21 | 0.93-1.47x | 0.73-0.75x |
| Filter 3×3, 2048², 1 | 3.52 | 1.85 | 1.78-2.20x | 0.79-1.01x |
| Filter 3×3, 2048², 16 | 9.17 | 8.22 | 0.94-1.39x | 1.04-1.04x |
| Filter 3×3, 4096², 1 | 11.8 | 5.86 | 1.77-2.33x | 2.15-2.49x |
| Filter 3×3, 4096², 16 | 37.9 | 28.8 | 0.96-1.86x | 1.45-1.60x |
| Filter 3×3, 8192², 16 (not kept) | 164 | 159 | 0.91-1.15x | 0.95-1.00x |
| Slope, 64² (not kept) | 0.136 | 0.147 | 0.48-2.52x | 3.01-8.29x |
| Slope, 512² | 0.648 | 0.226 | 1.82-4.90x | 3.19-3.61x |
| Slope, 1024² | 1.52 | 0.505 | 2.45-3.69x | 1.60-2.07x |
| Slope, 2048² | 3.8 | 1.95 | 1.75-2.10x | 0.99-1.04x |
| Slope, 4096² | 13.4 | 6.54 | 1.89-2.32x | 1.75-1.93x |
| Slope, 8192² (not kept) | 51.5 | 50.2 | 0.98-1.11x | 0.88-0.98x |
| Chain, 2^20, 6 steps | 1.16 | 0.851 | 1.19-1.66x | 0.76-0.87x |
| Chain, 2^21, 6 | 1.81 | 1.24 | 1.32-1.66x | 0.94-0.99x |
| Chain, 2^23, 6 | 5.89 | 3.92 | 1.16-1.58x | 2.22-2.39x |
| Chain, 2^24, 6 | 11.4 | 7.43 | 1.40-1.64x | 2.36-2.43x |

- The cases that are not kept run the same code as before: their spread, above
  all at 64², is the noise of the method.
- On Linux the gain is steady at 4096² and from 2^23 elements, 32 MiB and more.
  Below, the C library already uses freed memory again; the ratios scatter
  around 1 there, some below, and one session cannot tell noise from a loss.
- A second Linux session repeated twelve cases of 1 to 16 MiB in ten alternating
  pairs of processes. A loss was defined beforehand as a median more than 5%
  slower and slower in at least 8 pairs: none was found. The closest, one filter
  pass at 512², went from 0.101 to 0.112 ms and was slower in 7 pairs.
- A result kept by the caller gives nothing back: the next call creates a new
  grid, as before.

The Linux figures come from a virtual machine, not from an installed system.
