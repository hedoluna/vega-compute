# Can a new driver or shader speed up LLMs here? — 2026-12-29

[Why this project exists](../why-this-project-exists.md) · [Plan](../history/plan-and-increment-history.md)

Before considering a custom Windows driver for the Radeon Vega iGPU, two safe
trials asked where the time goes, and two more measured the ceilings. The bar, set before measuring: keep going only
if there is at least 20% to gain over the CPU.

**Answer: no driver work. A small change to a llama.cpp shader makes the iGPU read
prompts 27% to 37% faster (section 6), and a second one brings it to 1.71 times the
original (section 7), well past the bar; writing stays on the CPU.
Corrected on 2026-12-31: the first version stopped the shader work on a peak that
was half of the real one (section 3).** All runs on AC power, one machine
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
| × 512 columns (reading a prompt) | 687 GFLOPS (1,034 with `fma`, section 5) | 688-748 GFLOPS |

- Our format is close to `Q4_0` but not identical: the scales are FP32 in a
  separate buffer. Errors against NumPy were about 3e-7 with FP32 activations
  and up to 1.5e-3 with FP16.
- Splitting each row among threads made the vector product about three times
  faster than the first, one-thread-per-row attempt.

## 3. Achievable peak without memory traffic

[Script](../../benchmarks/igpu_peak.py) ·
[raw samples](../../benchmarks/results/llm-igpu/igpu-peak-p14s-ac-2026-12-31.json),
[first session](../../benchmarks/results/llm-igpu/igpu-peak-p14s-ac-2026-12-29.json).
Multiply-add chains in registers, best of 1 to 32 chains, median of 30 runs.

| Precision | `a * m + c`, as first measured | Fused form | On paper (7 CUs at 1.6 GHz) |
|---|---:|---:|---:|
| FP32, `vec4` | 689 GFLOPS | 1,411 GFLOPS | about 1,430 GFLOPS |
| FP16, `vec4` | 1,375 GFLOPS | 2,821 GFLOPS | about 2,870 GFLOPS |
| FP16, `vec2` | 507 GFLOPS | 2,569 GFLOPS | about 2,870 GFLOPS |

**The hardware reaches about 98% of the paper figure. The first version of this
section reported half of it as the achievable peak: that was the test shader.**
The machine code, read through the driver's public `VK_AMD_shader_info`
extension, shows why:

- FP16: `a * m + c` becomes two instructions, `v_pk_mul_f16` and `v_pk_add_f16`.
  Written as `fma(a, m, c)` it becomes one, `v_pk_fma_f16`.
- FP32: the operation was already fused, but one instruction reads at most one
  shared (scalar) register and both constants lived there. The compiler copied
  one before almost every operation. The fused form keeps them in per-invocation
  registers and unrolls the loop 32 times.
- The clock was not read directly. With 64 lanes in each of 7 CUs, 1,411 GFLOPS
  needs at least 1.57 GHz.
- An even earlier version of the script reported 4.4 TFLOPS in FP32. The lanes of
  each vector held equal values and the compiler computed only one of them.

## 4. The ceiling once weights are unpacked

[Script](../../benchmarks/igpu_unpack.py) ·
[raw samples](../../benchmarks/results/llm-igpu/igpu-unpack-p14s-ac-2026-12-31.json),
[first session](../../benchmarks/results/llm-igpu/igpu-unpack-p14s-ac-2026-12-29.json).
The instruction mix of the tiled product with every operand in registers, best
tile, median of 20 runs.

| Test, FP16 | Separate operations | With `fma` |
|---|---:|---:|
| Pure peak (section 3) | 1,375 | 2,821 |
| Kernel pattern, unpacking replaced by one addition | 1,187 | 2,196 |
| Kernel pattern with 4-bit unpacking | 1,050 | 1,779 |

## 5. The product with `fma`

[Script](../../benchmarks/igpu_matmul.py) ·
[raw samples](../../benchmarks/results/llm-igpu/igpu-matmul-p14s-ac-2026-12-31.json).
The 8960×1536 product of section 2 × 512 columns, FP16 activations, medians of
10 runs. Only the accumulation changed; the error against NumPy stayed at 1.4e-3
to 1.5e-3.

| Tile, rows × columns | `t += w * x` | `fma` |
|---|---:|---:|
| 4 × 4 | 638 GFLOPS | 740 GFLOPS |
| 4 × 8 | 781 GFLOPS | 1,034 GFLOPS |
| 8 × 8 | 759 GFLOPS | 972 GFLOPS |
| 4 × 16 | 665 GFLOPS | 812 GFLOPS |
| 8 × 16 | 682 GFLOPS | 897 GFLOPS |

- With FP32 activations `fma` changed nothing beyond noise.
- The first version of this record estimated that at most 1,050 GFLOPS were
  possible, called 900 unlikely and stopped the shader work there. Both
  statements rested on the wrong peak. The best product is now at 1,034, 58% of
  the corrected ceiling.
- llama.cpp ran at 688-748 GFLOPS on 2026-12-29 with a similar format. That is
  not a side-by-side comparison. Its shaders already fuse the operation; section 6
  covers what slowed them down.
- Only reading the prompt can gain. Writing a token is bound by memory.
- A kernel that caches activations in shared memory was not tried.

## 6. A change to llama.cpp's own shader

[Patch](../../benchmarks/results/llm-igpu/llama-mul-mm-whole-sums-b13793.patch) ·
[script](../../benchmarks/llama_prompt_ab.py) ·
[raw samples](../../benchmarks/results/llm-igpu/llama-prompt-patched-p14s-ac-2026-12-31.json).

llama.cpp already writes `fma` and gets `v_pk_fma_f16`. The waste is elsewhere. For
`Q4_0` the inner loop has 122 instructions and 32 of them compute: on every turn
AMD's compiler splits each FP16 pair of partial sums into two registers and packs it
again. The patch carries each pair across the loop as one 32-bit integer. The loop
drops to 74 instructions with the same 32 multiply-adds.

Reading 512 tokens with Qwen2.5 1.5B, builds in alternating order, medians of 15
repetitions with the range in brackets, tokens per second:

| Format | CPU, 8 threads | iGPU, original | iGPU, patched | Patched / original |
|---|---:|---:|---:|---:|
| `Q4_0` | 150.3 (146.4-154.7) | 233.7 (233.1-234.1) | 296.0 (293.3-297.1) | 1.27 |
| `Q4_K_M` | 196.8 (188.1-205.1) | 208.2 (207.8-208.6) | 285.8 (285.1-286.5) | 1.37 |

- An earlier session the same day, without the CPU, gave the same two ratios.
- Both iGPU builds come from the b13793 sources with the same tools; only
  `ggml-vulkan.dll` differs. The CPU column is the official b13793 build.
- llama.cpp's own `test-backend-ops`, which compares the GPU with the CPU, passed on
  the patched build for `MUL_MAT` and `MUL_MAT_ID` with no failures. One 80-token
  answer at temperature 0 was identical in both builds.
- The shader variant was worked out from the source and the startup line. Capturing
  it live crashed `llama-bench`.
- The change applies to FP16 sums without cooperative matrices. Tried on one GPU and
  one driver only; other GPUs could gain nothing or lose.
- Repeated the same day on llama.cpp's `master` (08bf0f4): 232 to 295 (`Q4_0`) and 206
  to 283 (`Q4_K_M`), identical perplexity, and 5926 of its matrix tests passed.
- Proposed on 2027-01-01 as [#36461](https://github.com/ggml-org/llama.cpp/pull/36461),
  with this [version of the patch](../../benchmarks/results/llm-igpu/llama-mul-mm-packed-sums-pr36461.patch).
  llama.cpp is under the MIT licence.

## 7. A larger tile

[Patch, on top of the previous one](../../benchmarks/results/llm-igpu/llama-large-tile-gcn-windows-08bf0f4.patch) ·
[raw samples](../../benchmarks/results/llm-igpu/llama-prompt-large-tile-p14s-ac-2026-12-31.json).

llama.cpp computes the result in tiles. On this GPU family it used 128x128 tiles only
with the Linux driver, and 64x64 on Windows. The second patch turns the larger tile on
for AMD's Windows driver and computes the fixed part of the shared-memory addresses
once, before the loop.

Same model and 512 tokens, llama.cpp 08bf0f4, alternating order, medians of 10
repetitions with the range in brackets, tokens per second:

| Format | Original | First patch | Both patches | Both / original |
|---|---:|---:|---:|---:|
| `Q4_0` | 228.7 (224.9-229.6) | 292.5 (290.0-293.7) | 391.9 (384.9-396.6) | 1.71 |
| `Q4_K_M` | 205.6 (204.3-206.5) | 280.8 (276.9-282.4) | 352.3 (348.0-354.5) | 1.71 |

- At ten prompt lengths from 17 to 512 tokens the larger tile was faster than the
  medium one or within 2% of it (3 repetitions each, one session).
- Without the first patch the larger tile gave only 244 and 234 tokens per second
  (3 repetitions). Why was not checked.
- In llama.cpp's own speed test the larger tile was slower for `f32` and `bf16`
  weights, so the patch leaves them out.
- The same 5926 tests passed, perplexity was identical, and writing speed did not change.
- One machine only. Larger tiles and an unrolled loop were tried and dropped: slower
  in several cases.
- Not proposed to llama.cpp yet: it accepts one open proposal at a time from new
  contributors.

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
