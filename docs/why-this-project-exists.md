# Why this project exists

I have a laptop with a Ryzen 7 PRO 4750U and its integrated Radeon Vega
graphics. I want to get out of it whatever performance it still has, for local
language models and for ordinary number crunching. The obvious first idea is to
find a better Windows driver. This page explains why that did not work out, and
what I do instead.

Facts below were checked on 2026-12-29. Drivers move, so check them again.

## Where the driver limits you

- **The graphics driver is on an older branch.** This laptop runs Windows driver
  `31.0.21927.6001`. That is the version listed for AMD's separate
  [Polaris and Vega package, 26.12.1](https://www.guru3d.com/download/amd-radeon-software-adrenalin-26121-driver-download/).
  The listing names Radeon VII, RX Vega and RX 400/500, not this APU, so the
  match is in the version number.
- **ROCm does not list this GPU.** The chip is `gfx90c`. It is missing from the
  [supported list of the HIP SDK for Windows 7.2.0](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html).
  There are community workarounds; I have not tried them.
- **OpenCL stops at 2.0 on the device.** `clinfo` reports an OpenCL 2.1 platform
  and an OpenCL 2.0 device.
- **DirectML is in maintenance mode.** It still works and still gets fixes, but
  [Microsoft plans no new features](https://github.com/microsoft/DirectML) and
  points to Windows ML.

Vulkan is the path that works today, which is why the GPU code here uses it.

## Why not another driver

I found no replacement driver for this chip on Windows.

- [Collabora is porting RADV](https://www.opensourceforu.com/2026/07/valve-funds-collabora-to-port-open-source-radv-vulkan-driver-to-windows/),
  Mesa's open Vulkan driver, to Windows, with Valve's sponsorship. It replaces
  the user-space part only and still talks to AMD's kernel driver, through
  undocumented interfaces that a driver update can break.
- [amdgpu-wddm](https://github.com/D-Ogi/amdgpu-wddm) is a community WDDM stack,
  kernel part included. It is developed and verified on the BC-250 (`gfx1013`);
  its page does not mention `gfx90c`.
- Writing one means a Windows kernel driver for a GPU, plus
  [Microsoft's signing process](https://learn.microsoft.com/en-us/windows-hardware/drivers/dashboard/driver-signing-offerings).
  That is far beyond this project.

I have not tested either of the two projects. On Linux the open AMD drivers are
a different story, which I have not measured on this machine.

## What I do instead

Vega Compute stays above the driver. It runs the same work on NumPy, compiled
CPU code and Vulkan, times each one including the copies, and checks the results
agree. You then use whatever wins on your machine. Sometimes that is the GPU,
often it is the CPU, and sometimes it is a library you already have.

## And local LLMs?

I expected this hardware to be useless for them. A small model turns out to run
at a comfortable speed. The integrated GPU does not help: on AC power the CPU
was faster.

The runs used Qwen2.5 1.5B Instruct, `Q4_K_M`, llama.cpp build 13793, on AC
power with the Windows "Balanced" plan, on one machine.

### With a real prompt

`llama-server` with an 8192-token context. The prompt was text from this
repository's README followed by "Summarize the text above in five bullet
points.", with at most 200 tokens of answer. The GPU runs put all layers on
Vulkan. Each cell is the median of three runs.

| Wait before the answer | CPU, 4 threads | CPU, 8 threads | CPU, 16 threads | GPU |
|---|---:|---:|---:|---:|
| about 500 tokens | 4.1 s | 2.6 s | 2.5 s | 2.9 s |
| about 2,000 tokens | 16.5 s | 10.8 s | 10.2 s | 11.7 s |
| about 6,000 tokens | 61.4 s | 39.6 s | 37.7 s | 51.0 s |

| Writing, tokens per second | CPU, 4 threads | CPU, 8 threads | CPU, 16 threads | GPU |
|---|---:|---:|---:|---:|
| about 500 tokens | 30 | 34 | 33 | 22 |
| about 2,000 tokens | 26 | 30 | 28 | 21 |
| about 6,000 tokens | 17 | 22 | 23 | 17 |

In the first of the three rounds some CPU runs were far slower: up to 124 s of
waiting and as little as 2 tokens per second. The other two rounds agreed with
each other. I do not know the cause; the
[raw timings](../benchmarks/results/llm-igpu/llm-prompt-p14s-ac-2026-12-29.json) include them.

A short text is answered in a few seconds. A long one takes over half a minute
before the first word. On battery, earlier, one answer gave ten points instead
of five and got a CPU/GPU comparison wrong, so check what a model this small
tells you.

### With synthetic tokens

`llama-bench`, 8 threads, 3 repetitions, 512 random tokens to read and 128 to
write:

| Tokens per second (mean ± standard deviation) | Reading | Writing |
|---|---:|---:|
| CPU, first run | 213.9 ± 2.6 | 37.1 ± 0.1 |
| Vulkan | 210.5 ± 0.3 | 24.3 ± 0.1 |
| CPU, second run | 217.3 ± 0.7 | 36.9 ± 0.6 |

Both methods agree: with the official build, reading is close and writing is clearly
faster on the CPU.

### Could a better driver help?

For writing, I found no sign of it: the iGPU reads memory no faster than the CPU.
Reading a prompt did not need a new driver, only a better shader. On 2026-12-31 a
small patch to llama.cpp took the iGPU from 208 to 286 tokens per second on this
model, against 197 for the CPU in the same session. A second patch, measured in a later
session, reached 352. These are trials on one machine. The first patch was
[proposed to llama.cpp](https://github.com/ggml-org/llama.cpp/pull/36461) on 2027-01-01. See the
[trials and their numbers](experiments/2026-12-29-llm-igpu-driver-shader-trials.md).

### What is still missing

- Larger models. They are likely to be slow on this machine.
- Other quantizations, and a split of layers between CPU and GPU.

Vega Compute does not run language models. llama.cpp does, and it is the tool
to use for that today. If you have numbers from a Vega APU, I would like to see
them.
