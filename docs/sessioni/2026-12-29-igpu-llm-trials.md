# Can a new driver or shader speed up LLMs here? — 2026-12-29

[Why this project exists](../why.md) · [Plan](../../PLAN.md)

Before considering a custom Windows driver for the Radeon Vega iGPU, two safe
trials asked where the time goes. The bar, set before measuring: keep going only
if there is at least 20% to gain over the CPU.

**Answer: not found, so no driver work.** All runs on AC power, one machine
(Ryzen 7 PRO 4750U, DDR4-3200 dual channel, 51.2 GB/s theoretical).

## 1. Memory bandwidth and latency

[Script](../../benchmarks/igpu_bandwidth.py) ·
[raw samples](../../benchmarks/igpu-bandwidth-p14s-ac-2026-12-29.json).
Median GB/s over ten rounds; the CPU column is the best of 4, 8 and 16 threads.

| Operation | iGPU | CPU |
|---|---:|---:|
| Read, threads walking memory linearly | 30.3 | 35.2 |
| Read, threads scattered | 13.2 | 33.6 |
| Write | 27.8 | 13.6 |
| Copy (read plus write) | 33.9 | 18.9 |

- Writing a token is mostly reading weights, and there the iGPU did not beat the
  CPU. The access pattern alone changed its result by more than a factor of two.
- A submit-and-read-back round trip took about 0.5 ms, each extra submission
  about 80 µs and each dispatch inside one about 5 µs. How many llama.cpp
  issues per token was not measured.

## 2. Our own multiplication shaders

[Script](../../benchmarks/igpu_matmul.py) ·
[raw samples](../../benchmarks/igpu-matmul-p14s-ac-2026-12-29.json) ·
[llama.cpp timings](../../benchmarks/llama-vulkan-ops-p14s-ac-2026-12-29.txt)
(build 13793, `GGML_VK_PERF_LOGGER=1`).

One 8960×1536 product with 4-bit weights, the size of a feed-forward layer in
Qwen2.5 1.5B:

| Product | Our best shader | llama.cpp, `Q4_0` |
|---|---:|---:|
| × 1 vector (writing a token) | 366 µs | 263 µs median (246-379) |
| × 512 columns (reading a prompt) | 687 GFLOPS | 688-748 GFLOPS |

- Our format is close to `Q4_0` but not identical: the scales are FP32 in a
  separate buffer. Errors against NumPy were about 3e-7 with FP32 activations
  and up to 1.5e-3 with FP16.
- Splitting each row among threads made the vector product about three times
  faster than the first, one-thread-per-row attempt.
- The matrix product reaches about half of the chip's theoretical peak in both
  implementations. A better kernel may exist; these are simple tiles without
  shared-memory caching.

## What the model itself does

Qwen2.5 1.5B, `llama-bench`, 8 threads, 3 repetitions, tokens per second:

| Format | Reading, CPU / iGPU | Writing, CPU / iGPU |
|---|---:|---:|
| `Q4_K_M` | 204 / 212 | 35 / 27 |
| `Q4_0` | 157 / 234 | 38 / 28 |

The `Q4_0` file was requantized from `Q4_K_M`, and the effect on answer quality
was not assessed. These runs are a little different from the ones in
[why.md](../why.md), taken earlier the same day.

## Not tried

A Linux driver stack, RADV on Windows, a kernel driver, other models and longer
optimization of the matrix kernel.
