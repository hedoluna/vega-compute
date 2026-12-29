# Measuring on Linux from a USB drive

Goal: the same iGPU and LLM measurements as on Windows, with the open AMD stack
(`amdgpu` and Mesa RADV), to see whether the Windows driver leaves performance on
the table. A virtual machine does not work for this: its guest does not get the
real iGPU.

## What to get

- A USB 3 drive of 32 GB or more. An external SSD is better than a flash stick.
- A second, smaller drive or another way to copy the results out.

## Prepare on Windows

1. Check that you have the BitLocker recovery key. Changing firmware settings can
   make Windows ask for it.
2. Download an Ubuntu desktop ISO (24.04 LTS or later) from
   <https://ubuntu.com/download/desktop> and verify its published SHA256.
3. Write it with [Rufus](https://rufus.ie) and set a **persistent partition** of
   at least 16 GB. A persistent live drive does not need the installer, so the
   internal disk is not touched. Do not run "Install Ubuntu".

## On Linux

Boot from the drive (F12 on ThinkPad), choose "Try Ubuntu", connect charger and
network.

```bash
sudo apt-get update
sudo apt-get install -y git python3-venv mesa-vulkan-drivers vulkan-tools libgomp1
vulkaninfo --summary          # must show RADV and the AMD GPU, not only llvmpipe

git clone https://github.com/hedoluna/vega-compute
cd vega-compute
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[jit,vulkan,compare]"
```

llama.cpp, the same build as on Windows (`b13793`), and the same model:

```bash
mkdir -p ../llm && cd ../llm
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b13793/llama-b13793-bin-ubuntu-vulkan-x64.tar.gz
curl -L -o q15.gguf https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
sha256sum -c <<'SUMS'
e6694aa8a60d19d29cb3efc112952f30d38cfb758dd1d55ac5fa32063d414897  llama-b13793-bin-ubuntu-vulkan-x64.tar.gz
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  q15.gguf
SUMS
tar xf llama-b13793-bin-ubuntu-vulkan-x64.tar.gz
cd ../vega-compute
find ../llm -name llama-bench  # its folder goes to --llama
```

Run, with nothing else open:

```bash
python benchmarks/linux_suite.py --out ../linux-run \
    --llama ../llm/FOLDER_FOUND_ABOVE --model ../llm/q15.gguf
```

It refuses to run on battery or without a hardware Vulkan GPU, and stops if the
charger is unplugged. Copy the whole `linux-run` folder back to Windows.

## Reading the results

- Compare with [the LLM and shader trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md),
  [repeated filters](experiments/2026-12-29-filters-cpu-vs-igpu.md) and the
  [FFT trial](experiments/2026-12-29-fft-igpu-vs-cpu.md).
- Compare the CPU columns first. If the CPU also differs a lot from Windows, the
  power settings differ and the GPU numbers cannot be attributed to the driver.
- On Windows the CPU ran `llama-bench` from the CPU build. Here both use the
  Vulkan build, with `-ngl 0` for the CPU.
- Worth changing Mesa only if RADV is clearly faster, or shows a clear
  bottleneck. The bar used before was 20% over the CPU.
