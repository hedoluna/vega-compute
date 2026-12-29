# FFT on the iGPU against the fft library and SciPy — 2026-12-29

[Next steps](../roadmap-next-steps-and-results.md)

Question: can the Radeon Vega iGPU compute FFTs faster than the CPU, using
[fft](https://github.com/hedoluna/fft) (commit 1518765, unchanged) as reference?

**Answer for this radix-4 shader: no. Single transforms are far slower; batches
with data copies are at best on par with SciPy.**

## Method

[`benchmarks/fft_igpu.py`](../../benchmarks/fft_igpu.py): Stockham radix-4 in
WGSL, FP32, one global memory pass per two levels.
[`Ref.java`](../../benchmarks/fft_reference/Ref.java) runs the library. AC power,
Ryzen 7 PRO 4750U. Maximum relative error against NumPy FP64 was about 2e-7,
like SciPy FP32. Medians of 9 runs, three rounds.

Milliseconds, range over the rounds (two for Java). The iGPU column includes
upload and readback:

| Points × batch | iGPU | SciPy, 1 or all threads | fft, one thread | fft, parallel |
|---|---:|---:|---:|---:|
| 1024 × 1 | 0.563–1.38 | 0.0145–0.0279 | 0.0132–0.0197 | – |
| 1024 × 64 | 0.885–1.86 | 0.159–0.506 | 0.743–1.27 | 3.4–3.52 |
| 1024 × 1024 | 8.18–29.4 | 4.01–8.04 | 39.8–51.8 | 3.85–3.88 |
| 4096 × 1 | 0.554–0.822 | 0.0251–0.0345 | 0.0798–0.101 | – |
| 4096 × 64 | 2.53–18.9 | 1.1–1.92 | 5.34–6.42 | 1.22–1.45 |
| 4096 × 1024 | 27.5–73.1 | 15.7–23 | 85.5–90 | 15.8–16.6 |
| 16384 × 1 | 0.695–1.68 | 0.0708–0.167 | 0.334–0.392 | – |
| 16384 × 64 | 9.45–32.4 | 5.52–8.23 | 21–26.4 | 8.19–11.1 |
| 65536 × 1 | 1.05–5.16 | 0.671–1.25 | 2.12–2.74 | – |
| 65536 × 64 | 42.8–70.8 | 30.7–44.8 | 154–178 | 58.8–61.7 |

Raw samples: [`benchmarks/results/fft/`](../../benchmarks/results/fft).

## Limits

- iGPU times moved up to about 5 times between rounds; the cause was not
  verified, so no single round should be quoted.
- The Java side is not JMH and repeats one signal across the batch.

## Second attempt: workgroup memory and mapped copies

[`benchmarks/fft_local.py`](../../benchmarks/fft_local.py) computes radices up to
256 in workgroup memory (32 KB), so 65536 points need 2 global passes instead of
8, and moves data through persistent mapped buffers.

**Better than the radix-4 shader on large batches, still not faster than SciPy
except for a tie or slight win at 65536 × 64.** Single transforms stay slower.

Milliseconds with copies, range of medians over three rounds:

| Points × batch | Queue copies | Mapped copies | SciPy, all threads |
|---|---:|---:|---:|
| 1024 × 1024 | 7.87–9 | 7.72–10.5 | 4.23–5.11 |
| 4096 × 1024 | 34–57.1 | 23.3–30.8 | 15.9–19.3 |
| 65536 × 64 | 39.5–74.9 | 29.2–44.1 | 30.6–50.2 |
| 65536 × 1 | 1.28–6.71 | 1.29–7.16 | 0.919–1.6 |

Compute alone improved on radix-4 by about 1.2–1.9 times on large batches. Mapped
copies helped large batches by about 1.15–1.8 times and did not help small ones.
Rounds 1 and 2 used earlier scripts with the same engine (round keys differ
slightly); round 3 used the script above.

Raw samples: `shared-p14s-ac-2026-12-29-*.json` in
[`benchmarks/results/fft/`](../../benchmarks/results/fft).
