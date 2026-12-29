# Can a new driver or shader speed up LLMs here? — 2026-12-29

[Why this project exists](../why-this-project-exists.md) · [Plan](../history/plan-and-increment-history.md)

Before considering a custom Windows driver for the Radeon Vega iGPU, two safe
trials asked where the time goes, and two more measured the ceilings. The bar, set before measuring: keep going only
if there is at least 20% to gain over the CPU.

**Answer: not found, so no driver work.** All runs on AC power, one machine
(Ryzen 7 PRO 4750U, DDR4-3200 dual channel, 51.2 GB/s theoretical).

## 1. Memory bandwidth and latency

[Script](../../benchmarks/igpu_bandwidth.py) ·
[raw samples](../../benchmarks/results/llm-igpu/igpu-bandwidth-p14s-ac-2026-12-29.json).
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
[raw samples](../../benchmarks/results/llm-igpu/igpu-matmul-p14s-ac-2026-12-29.json) ·
[llama.cpp timings](../../benchmarks/results/llm-igpu/llama-vulkan-ops-p14s-ac-2026-12-29.txt)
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
- An earlier version of this record said the matrix product reached about half of
  the theoretical peak. That compared FP16 work with the FP32 figure. The next
  section measures the peaks instead.

## 3. Achievable peak without memory traffic

[Script](../../benchmarks/igpu_peak.py) ·
[raw samples](../../benchmarks/results/llm-igpu/igpu-peak-p14s-ac-2026-12-29.json). Chains of
`a = a * m + c` in registers, best of 1 to 64 chains, median of 30 runs.

| Precision | Measured | On paper (7 CUs at 1.6 GHz) |
|---|---:|---:|
| FP32, `vec4` | 690 GFLOPS | about 1,430 GFLOPS |
| FP16, `vec4` | 1,376 GFLOPS | about 2,870 GFLOPS |
| FP16, `vec2` | 508 GFLOPS | about 2,870 GFLOPS |

- Both `vec4` peaks are about half of the paper figure. The GPU clock under load
  was not recorded, so the reason is not known.
- The matrix product, at about 690-750 GFLOPS, is roughly half of the FP16 peak
  measured here. A real kernel also has to load activations and unpack 4-bit
  weights, so it cannot reach that peak.
- The bar set before this measurement was: above 1.4 TFLOPS, try to write a
  better kernel; below 1, stop; in between, the margin is modest. The result is
  in between, just under the upper line.
- A first version of the script reported 4.4 TFLOPS in FP32. The lanes of each
  vector held equal values and the compiler computed only one of them.

## 4. The ceiling once weights are unpacked

[Script](../../benchmarks/igpu_unpack.py) ·
[raw samples](../../benchmarks/results/llm-igpu/igpu-unpack-p14s-ac-2026-12-29.json). The
instruction mix of the tiled product with every operand in registers, best tile,
median of 20 runs.

| Test | GFLOPS |
|---|---:|
| Pure FP16 peak (section 3) | 1,376 |
| Kernel pattern, unpacking replaced by one addition | 1,187 |
| Kernel pattern with 4-bit unpacking | 1,050 |
| Real matrix product today (ours and llama.cpp) | about 690-750 |

- A real kernel also has to load weights and activations, so it would end up
  below 1,050. The room left is at most about 40%, on reading the prompt only.
- Clearing the 20% bar would take about 900 GFLOPS, 86% of this ceiling. Today's
  kernels are near 70%. That looks unlikely, so the LLM work stops here.
- A kernel that caches activations in shared memory was not tried. It remains a
  possible exercise, not a priority.

## What the model itself does

Qwen2.5 1.5B, `llama-bench`, 8 threads, 3 repetitions, tokens per second:

| Format | Reading, CPU / iGPU | Writing, CPU / iGPU |
|---|---:|---:|
| `Q4_K_M` | 204 / 212 | 35 / 27 |
| `Q4_0` | 157 / 234 | 38 / 28 |

The `Q4_0` file was requantized from `Q4_K_M`, and the effect on answer quality
was not assessed. These runs are a little different from the ones in
[why-this-project-exists.md](../why-this-project-exists.md), taken earlier the same day.

## Not tried

A Linux driver stack, RADV on Windows, a kernel driver, other models and longer
optimization of the matrix kernel.
