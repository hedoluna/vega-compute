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

I expected this hardware to be useless for them. A first measurement says
otherwise, for a small model: the integrated GPU beat the CPU.

Qwen2.5 1.5B Instruct, `Q4_K_M`, llama.cpp build 13793, `llama-bench` with
3 repetitions, on battery:

| Tokens per second (mean ± standard deviation) | Reading the prompt (512) | Writing the answer (128) |
|---|---:|---:|
| CPU, 8 threads, first run | 64.6 ± 9.5 | 10.4 ± 2.3 |
| Vulkan, all layers on the GPU | 108.8 ± 1.7 | 14.0 ± 0.7 |
| CPU, 8 threads, second run | 63.1 ± 1.9 | 9.9 ± 0.9 |

```sh
llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -t 8 -p 512 -n 128 -r 3          # CPU build
llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -t 8 -p 512 -n 128 -r 3 -ngl 99  # Vulkan build
```

So the GPU was about 1.7 times faster at reading the prompt and about 1.4 times
faster at writing.

What this does not show:

- One machine, one small model, a short session on battery. These are not the
  numbers you should expect on AC power.
- I only tried 8 CPU threads. A better thread count could narrow the gap.
- Larger models are untested. Vulkan reports about 8 GB available to the GPU,
  which is shared system memory, so a model that loads may still be too slow to
  enjoy.
- Vega Compute does not run language models. llama.cpp does, and it is the tool
  to use for that today.

If you have other numbers from a Vega APU, I would like to see them.
