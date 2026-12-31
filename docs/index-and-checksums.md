# Data index and SHA256 catalog

Where the documents and the raw measurement data are, with their hashes.

## Layout

| Path | Contents |
|---|---|
| `docs/` | This index, [why the project exists](why-this-project-exists.md), [next steps and results](roadmap-next-steps-and-results.md) |
| `docs/releases/` | One record per release |
| `docs/experiments/` | Measurement and engineering records, `<date>-<topic>.md` |
| `docs/history/` | The plan and the numbered increment logs |
| `docs/checksums/` | Snapshot manifest |
| `benchmarks/` | Measurement scripts |
| `benchmarks/results/<topic>/` | Raw samples, mostly `<topic>-p14s-<session>.json`; `a` ascending order, `b` descending |
| `benchmarks/data/` | Extracted input data |
| `src/vega_compute/`, `tests/` | `<module>.py` and `test_<module>.py` |

Before 2026-12-29 the plan was `PLAN.md` in the root, this file `docs/indice.md`,
the records `docs/sessioni/` and the samples sat directly in `benchmarks/`.
Older text still uses those names.

## Pointers at old paths

The PyPI pages of published releases link to these paths on `main` and cannot be
edited. Each holds only a pointer: add no content and do not delete it.

| Old path | Now |
|---|---|
| `PLAN.md` | [plan-and-increment-history.md](history/plan-and-increment-history.md) |
| `docs/indice.md` | [index-and-checksums.md](index-and-checksums.md) |
| `docs/why.md` | [why-this-project-exists.md](why-this-project-exists.md) |
| `docs/sessioni/2026-12-28-fourteenth-increment.md` | [2026-12-28-increment-14-weighted-stencils-posix-monitor.md](history/2026-12-28-increment-14-weighted-stencils-posix-monitor.md) |
| `docs/sessioni/2026-12-28-fifteenth-increment.md` | [2026-12-28-increment-15-filters-report-doctor.md](history/2026-12-28-increment-15-filters-report-doctor.md) |
| `docs/sessioni/2026-12-28-opencl-vulkan.md` | [2026-12-28-opencl-vs-vulkan.md](experiments/2026-12-28-opencl-vs-vulkan.md) |
| `docs/sessioni/2026-12-29-filters-ac.md` | [2026-12-29-filters-cpu-vs-igpu.md](experiments/2026-12-29-filters-cpu-vs-igpu.md) |
| `docs/sessioni/2026-12-29-slope-kernel.md` | [2026-12-29-slope-kernel-speedup.md](experiments/2026-12-29-slope-kernel-speedup.md) |
| `docs/sessioni/2026-12-29-release-0.3.1.md` | [2026-12-29-release-0.3.1.md](releases/2026-12-29-release-0.3.1.md) |
| `benchmarks/crossover-2d-gpu-p14s.json` | [crossover-2d-gpu-p14s.json](../benchmarks/results/filters/crossover-2d-gpu-p14s.json) |

## Which file is authoritative

| Topic | File |
|---|---|
| What to try next; what worked and what did not | [roadmap-next-steps-and-results.md](roadmap-next-steps-and-results.md) |
| Why the project exists, drivers, LLM timings | [why-this-project-exists.md](why-this-project-exists.md) |
| Driver and shader trials for LLMs | [2026-12-29-llm-igpu-driver-shader-trials.md](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| Repeated filters up to 0.3.4, CPU stencil kernel | [2026-12-29-filters-cpu-vs-igpu.md](experiments/2026-12-29-filters-cpu-vs-igpu.md) |
| Several stencil taps per pass (prototype) | [2026-12-30-stencil-taps-per-pass.md](experiments/2026-12-30-stencil-taps-per-pass.md) |
| CPU thread count for stencil and slope | [2026-12-30-cpu-thread-counts.md](experiments/2026-12-30-cpu-thread-counts.md) |
| GPU filters: four steps per dispatch in shared memory | [2026-12-30-igpu-shared-memory-filters.md](experiments/2026-12-30-igpu-shared-memory-filters.md) |
| Waiting CPU threads slow the iGPU | [2026-12-31-waiting-cpu-threads-slow-the-igpu.md](experiments/2026-12-31-waiting-cpu-threads-slow-the-igpu.md) |
| CPU and iGPU at the same time; block bootstrap | [2026-12-31-cpu-and-igpu-together.md](experiments/2026-12-31-cpu-and-igpu-together.md) |
| CPU filters in cache tiles, direct writes | [2026-12-31-cpu-tiles-and-direct-writes.md](experiments/2026-12-31-cpu-tiles-and-direct-writes.md) |
| Slope with a vectorized arctangent, cost of the output grid | [2026-12-30-slope-vectorized-arctangent.md](experiments/2026-12-30-slope-vectorized-arctangent.md) |
| Several passes per row band (prototype) | [2026-12-29-filters-temporal-blocking.md](experiments/2026-12-29-filters-temporal-blocking.md) |
| FFT on the iGPU (prototype) | [2026-12-29-fft-igpu-vs-cpu.md](experiments/2026-12-29-fft-igpu-vs-cpu.md) |
| Mapped copies for the GPU filter, first trial | [2026-12-29-filters-mapped-copies.md](experiments/2026-12-29-filters-mapped-copies.md) |
| Measuring on Linux from USB | [linux-measurement-kit.md](linux-measurement-kit.md) |
| Slope kernel of 0.3.3 | [2026-12-29-slope-kernel-speedup.md](experiments/2026-12-29-slope-kernel-speedup.md) |
| Tests, coverage, CI on lavapipe | [2026-12-29-test-coverage-ci-gpu.md](experiments/2026-12-29-test-coverage-ci-gpu.md) and [reference](reference.md) |
| OpenCL | [2026-12-28-opencl-vs-vulkan.md](experiments/2026-12-28-opencl-vs-vulkan.md) |
| Each release | `releases/*-release-<version>.md` |
| Getting started | [README.md](../README.md) |
| Commands, diagnostics, limits, changes by version | [reference.md](reference.md) |
| Working rules | [AGENTS.md](../AGENTS.md) |
| Chronological history of the increments | [plan-and-increment-history.md](history/plan-and-increment-history.md) |

## Find a file by name or digest

The [complete SHA-256 manifest](checksums/vega-compute-efe29de.sha256) covers the 115
tracked files at `efe29de63f30fb0d2bd5fb448a6909e1593161d6`, including all
48 benchmark data files, the source, tests, session notes and the index at
that revision. The manifest itself was added later. It is an immutable
snapshot, not a list of the expected hashes of future revisions.

| Looking for | Start here |
|---|---|
| Matrix multiplication, tile selection and stability | [Initial profile](../benchmarks/results/matmul/matmul-first-profile-p14s-2026-12-27.json), [stability](../benchmarks/results/matmul/matmul-stability-p14s-2026-12-27.json) |
| Host transfers, full reads and 1D arithmetic | `benchmarks/results/transfers/transfers-*`, `readback-*`, `saxpy-*`, `chain-*` |
| Fused execution and first-call costs | `benchmarks/results/saxpy-chain/fusion-*`, `cpu-fused-*`, [startup](../benchmarks/results/saxpy-chain/startup-p14s.json) |
| Thread counts, tuning and real grids | `benchmarks/results/threads/threads-*`, [grid metadata](../benchmarks/data/analyze_river_real.json), [grid archive](../benchmarks/data/analyze_river_real.npz) |
| CPU vs Vulkan | [1D chain](../benchmarks/results/saxpy-chain/crossover-gpu-p14s.json), [2D filter](../benchmarks/results/filters/crossover-2d-gpu-p14s.json), [timing boundaries](releases/2026-12-28-release-0.2.0.md) |
| Published distributions | [Release checksums](#release-020--2026-12-28), [PyPI files](https://pypi.org/project/vega-compute/0.2.0/#files) |

The manifest hashes the exact Git blob bytes, **not** the Git object IDs.
Windows checkout conversion from LF to CRLF changes a file's byte count and
digest. To verify the snapshot without touching your working tree, run this
from the repository root in Git Bash or a POSIX shell:

```bash
revision=efe29de63f30fb0d2bd5fb448a6909e1593161d6
manifest="$PWD/docs/checksums/vega-compute-efe29de.sha256"
snapshot=$(mktemp -d) &&
git -c core.autocrlf=false archive "$revision" | tar -xf - -C "$snapshot" &&
(cd "$snapshot" && sha256sum -c "$manifest")
```

The tables below were recorded at different increments using local file
bytes. Keep those historical checksums when later code changes. Use the
manifest for a single revision, and compare built distributions with the
published bytes, not a rebuild.

## Uniqueness rule (deduplication)

Every artifact is identified by the full SHA256 of its content. Before adding
a new sample or document, compute its hash and check that it does not already
exist in this index: an identical hash means identical content, so you add a
reference, not a copy. Recompute command (PowerShell or Git Bash):

```bash
sha256sum <file>   # Git Bash / busybox
```

Duplicate check over a set:

```bash
sha256sum file1 file2 ... | awk '{print $1}' | sort | uniq -d
```

When this index was generated, the check over all the listed artifacts
returned zero duplicates. This index does not include the hash of itself
(self-reference); the hash of a session log is computed after any updates
to it.

## Raw session samples (benchmarks/)

| File | SHA256 | Bytes | Phase | Content |
|---|---|---:|---|---|
| threads-reps-p14s-a.json | `0a74521572a1d1dae4a716b50ddc3c0e343a826ac9e71a556e31b756b5471074` | 27,499 | battery | 27-rep calibration, ascending order |
| threads-reps-p14s-b.json | `8480a36d98b83829e6d4720e9005b6a65e598491672f75a06248ef586b2e8fd8` | 27,507 | battery | 27-rep calibration, descending order |
| threads-tune-p14s-a.json | `fcf067fdb8a433d9a3b853a465882ee013bdaf78375603241cffb2aec2654326` | 25,328 | battery | Optuna search seed 42, 30 trials/shape |
| threads-tune-p14s-b.json | `877913c96d219291a2ccf1d88dfbd95bb5b90093e8698690598871df130e8d99` | 25,288 | battery | Optuna search seed 7 |
| threads-ac-p14s-a.json | `3a9038f7c3e5f2f7cbeeb9951c0e65653d440af5e03868b1f119b7f932cf3367` | 27,759 | AC power | calibration with LHM sensors (Tctl/Tdie, Package) |
| threads-ac-p14s-b.json | `9c090000d8591df73bc623ac6ea76a66560ac213619f28563af49a39ff903989` | 27,763 | AC power | reversed calibration with sensors |
| threads-tune-ac-p14s-a.json | `5570b488ee9c4fd0e18bae4af6228446a56008198236ae99057b03da2d1c747b` | 25,580 | AC power | Optuna search seed 42 with sensors |
| threads-tune-ac-p14s-b.json | `431912bd92f7cd22681285aada9e5d20af42bdf19b5369122801ea0310b9a6a6` | 25,570 | AC power | Optuna search seed 7 with sensors |
| threads-app-p14s-a.json | `9765f2fa08b61acdbfb9a2cce6dfd5d17fbe796b941001cb5ed45175698e9d7e` | 39,832 | AC power | validation on the external application's `calculate_slope`, ascending order |
| threads-app-p14s-b.json | `06afda99b85dd5d28cccbb4c7ea6b739c54aa31a5f5ba80485d2dbf31af59bc7` | 39,797 | AC power | real-data validation, descending order |

## Raw samples of the eighth increment (benchmarks/)

| File | SHA256 | Bytes | Phase | Content |
|---|---|---:|---|---|
| threads-real-dem-p14s-a.json | `44a7ffdc67ccf26d1ac599c4750090c31ff6f8e63025709f98efdf900105b407` | 148,246 | AC power, LHM | real windows, passive OpenMP wait, ascending order |
| threads-real-dem-p14s-b.json | `3380cdcd15514d82f58502ed96de4b412cd71a04aa6050d781f04a50969f83cd` | 148,230 | AC power, LHM | real windows, passive wait, descending order |
| threads-app-p14s-passive.json | `6c4682035bd1828f2b12f90c7546c50235eabce38abda8c3251604069c05667f` | 31,850 | AC power | isolation: synthetic squares under passive wait, sensors absent |
| threads-real-dem-default-p14s-a.json | `3ccb0fcd421f6afa40d2f0291fa98586db5cd785b12a9a0012a86d35c1f445e7` | 146,340 | AC power | real windows, libgomp default, ascending order, sensors absent |
| threads-real-dem-default-p14s-b.json | `a784935d769d252420a456f79b28c4eeb6e4f75749844233a27ffd153c4a0cf6` | 146,424 | AC power | real windows, libgomp default, descending order, sensors absent |

## Extracted real data (benchmarks/data/)

| File | SHA256 | Bytes | Content |
|---|---|---:|---|
| analyze_river_real.npz | `fdce9c830b85169bd0637790c2925039aec81837b40c785faf1cf120eecd02e0` | 35,318,704 | 11 real `clip_dem_to_bounds` clips + projected grid 2102×1501, 26.72 m cell, float32; public test DEM, no private data |
| analyze_river_real.json | `5408a8e2e62e22421a7dd48471981a3c87e2252bef48cb39b7bc27331be6bf23` | 2,828 | LF hash; metadata: shapes, cells, elevation ranges, source and extract SHA256, external application commit |

On 2026-12-31 the grids got neutral labels (`area_01` to `area_11`) here and in the
`threads-app` and `threads-real-dem` samples; grids and timings are unchanged. The
samples still give the hash of the archive they were measured with, `7c60157c…`;
the snapshot in `docs/checksums/` also predates this.

Regenerable with `py -3.12 benchmarks/extract_real_dem.py --dem FILE --rivers NAME` (the geospatial
stack of the global Python 3.12); the npz hash depends on the GDAL version
doing the resampling: if it changes, the threads-ar sessions are no longer
comparable.

## Pre-existing samples cited in the plan (benchmarks/)

| File | SHA256 | Bytes | Note |
|---|---|---:|---|
| threads-p14s-a.json | `83d6ddd5ac927dbf89163c9e60bd0a8d1845942ada173b324d8cd52bab5ecf91` | 12,787 | previous sixth session, 9 reps |
| threads-p14s-b.json | `4e8802624082f83779a3d71b39b3dcd9556067af5a033257d72ca2c86d298f3d` | 12,729 | previous sixth session, reversed order |

## New code and tests from the session

| File | SHA256 | Bytes | Role |
|---|---|---:|---|
| src/vega_compute/monitor.py | `1a3401c67002116f4db24b994869ad68f50a35b74954f5e73c34f015144593f6` | 9,024 | power, load, sensors (WMI or snapshot) |
| src/vega_compute/tune.py | `a43c63e375d965a926acd18b2bcf93225d488d64c69fa8042af582ec8a0a0017` | 4,510 | thread search with Optuna |
| tests/test_monitor.py | `5fbd868a5f659ae36e5d703749e8fa1cfb0be856ad3300d25573b4ceb73554ae` | 5,300 | monitor tests |
| tests/test_tune.py | `868f7aff6c4e1925838ae3ccf30b8e0bfb694c13ff70cf852fb33d7e8e084bd3` | 1,819 | search tests |
| benchmarks/lhm_live.ps1 | `0f5600840ce0ec49d52d5cb76d2869d60172abc9a2bebded5ca8cf74972e95c4` | 1,790 | elevated CPU-only sensor helper |
| benchmarks/validate_slope.py | `58643523f6e5b5b60f99bca7923e82d054a9dc8407283a90c00b01015498c249` | 8,352 | validation on a real application (`--app-root`) |
| pyproject.toml | `43386ebadcc4386977c763b57aa0414934e8daf350fa9d5d42b2c428ffcde9b0` | 523 | added `tune` extra |
| benchmarks/extract_real_dem.py | `ba4ed723f59f6e55976989125244d32c66b34f6f0b018cee6b09c828bedfc369` | 5,762 | extraction of the real clips via the production path (dynamic imports, `--app-root`, `py -3.12`) |
| benchmarks/validate_analyze_river.py | `d0184f67ec7151908d944ca691ff3ba84e0339ac96ff16d1d2ef3069dd5795e7` | 10,255 | thread sweep on the real windows, `--omp-wait passive|default`, `--app-root` |

## Raw samples of the tenth increment (benchmarks/)

| File | SHA256 | Bytes | Phase | Content |
|---|---|---:|---|---|
| threads-1d-passive-p14s-a.json | `17d3ffd7e10287bff30fce4a097d20c1e2ba7c26236e9dcc41a10596a7b66969` | 27,769 | AC power, LHM | 1D sweep, passive OpenMP wait, ascending order |
| threads-1d-passive-p14s-b.json | `63a2773d364abdb52dd511247e4829f087764f2490a36a7ecb224062258bd23a` | 27,753 | AC power, LHM | 1D sweep, passive wait, descending order |
| threads-1d-default-p14s-a.json | `6e9a782101a8606e87fff902ce5f74dd769bbe6bf84da023d5ae8af3deb3df5c` | 27,767 | AC power, LHM | 1D sweep, libgomp default, ascending order |
| threads-1d-default-p14s-b.json | `a42b67cc169e11286571497ba2f23bce81683494bc8c68307bc854701e2f22b8` | 27,745 | AC power, LHM | 1D sweep, libgomp default, descending order |

Sweeps with `vega_compute.threads` (27 reps, full rotation), no code changes;
the LHM snapshot stays transient in `profiles/` (gitignored, per the note
below).

## Code and tests of the ninth increment

| File | SHA256 | Bytes | Role |
|---|---|---:|---|
| src/vega_compute/slope.py | `93ed78065cc8ecb25a91684908f943e0e85fd3f149c0bdeafd8e9cdde93a5837` | 2,788 | fused chain as a library: kernel + policy (16 default) + `fused_slope` |
| tests/test_slope.py | `1b54fab2469b86eef373409a81ec1bf3f74d45aec470401be99a39ff27edb73d` | 2,435 | NumPy parity, thread policy, mask restoration, degenerate shapes |

## Changes in the external application (uncommitted tree, base commit b9f49a0)

| File | SHA256 | Bytes | Change |
|---|---|---:|---|
| src/analysis.py | `c2c8360a526a27713c3c6ba443ed87376e46026c83d1366982dc56f018a79154` | 43,474 | `_compute_slope` gate in the two lines of `generate_probability_map` |
| src/config.py | `497c042557b28fab3a430adf8dd9780507494a16ab1fc5eeef4e0df270be1ca3` | 53,959 | `fused_slope_enabled()` read at runtime |
| analyze_river.py | `5499fc849bf8c075ed5ac4c1ea2cd88da5ca961a5e0aeb84018757f81198ffbd` | 52,623 | `--fused-slope` + environment restoration in `main()` |
| tests/test_analysis.py | `2d4f7609854c09b1d07ec08c90a1579a7e0c035221987b09a9d4436ffe6bc588` | 20,641 | 3 tests of the gate (default, opt-in, fallback) |
| README.md | `5fcef2b84b3b7c5403fb5196e38279dce9593ced202685c218ae11ccdcffd4dd` | 6,708 | `--fused-slope` example |
| requirements.txt | `a359d21456f42f95f902d1255afa6bc4057d6c3483206e039b4d29db7385ffcd` | 977 | documented optional accelerator |
| .wolf/STATUS.md | updated | — | resume section for the integration |

## External reference

| File | SHA256 | Bytes | Note |
|---|---|---:|---|
| external application: `src/processing.py` | `0d51cc01307cf5ad65c1c3447f71f15fc4f8c83ef518650d96dbf4b69ffe65e8` | 35,306 | commit b9f49a0; `calculate_slope` extracted verbatim by the harness: if the hash changes, the threads-app measurements are no longer comparable |

## Session log

| File | SHA256 | Bytes |
|---|---|---:|
| docs/history/2026-12-27-increment-07-thread-tuning-optuna.md | `0650dba7f74b4d106f96d35f339d20ac2b5de509173e6e93eac1fa1760f56dfe` | 8,411 |
| docs/history/2026-12-27-increment-08-real-dem-openmp-wait.md | `6aa3ac70559b9b81b31660a22aedb82a218ec8c8090f9f701a618d4b4fd4de40` | 6,852 |
| docs/history/2026-12-27-increment-09-slope-app-integration.md | `3eaa058bce69282074e494fc5a79ac7477aeedbc1b1bcb3a8b46799dcc264399` | 4,282 |
| docs/history/2026-12-27-increment-10-chain-threads-wait-policy.md | `14bb5d383952e4fa7d8942b483c75d99b71cee1c1c6ae28b90ba70c4f5b0c8bd` | 2,697 |
| docs/history/2026-12-27-increment-11-ocr-profiling.md | `e7de3d723742bb30a8d4574f6a31001f93761efa029ba4813e5f6004d7d3d9c5` | 3,113 |

Note (2026-12-28): the whole repository was translated to English for the
public release and the private-project references were genericized; the hashes
of the translated files were recomputed in place. The measurement JSONs are
untouched, so their hashes are unchanged.

## Code and measurements of the twelfth increment (2026-12-28)

| File | SHA256 | Bytes | Role |
|---|---|---:|---|
| src/vega_compute/policy.py | `ade484bc7442869557deda3a4b087ec1afb778172ce1a94fc701b9d6bdc64c54` | 2,182 | machine-local thread policy: defaults + calibrated file |
| src/vega_compute/calibrate.py | `e44a06d391703727d2cb3c79795c90f29111bc488f9d33d1a7b4f593aadb6be6` | 4,402 | one-command calibration writing the policy file |
| src/vega_compute/crossover.py | `0b56c74165c9eb4f0e3e31dc8301f9fe9de00b1ff295ee7a76ffff258d35e2eb` | 4,922 | GPU-resident crossover: NumPy vs policy CPU chain vs GPU paths |
| benchmarks/results/saxpy-chain/crossover-gpu-p14s.json | `c2f869850946816e25e8dc37b135461df417adee739e0fff97d05a6249254007` | 31,608 | iGPU sweep 4 sizes × 5 steps, 12 reps, seed 42 |
| tests/test_policy.py | `f5ee441adcb645a81d51220cfa896f982c18e86dd35f8075e3cf8f584d07e664` | 2,606 | policy: defaults, merge, env, malformed values, slope wiring |
| tests/test_calibrate.py | `86fa75e0051cf234736a6e3fb04acf7bd3527484c52bfecb8bacd1cd9e6fab17` | 2,948 | decision ties, CLI write, limit filter, 2D sweep smoke |
| tests/test_crossover.py | `da714cbcd409aab6ddcb6526ffdca802f276628e6762c532d3373a9155f657be` | 1,902 | crossover extraction and validation logic |
| docs/history/2026-12-28-increment-12-thread-policy-gpu-crossover-ci.md | `e64f295c8f0b5bd1e8f86a755eb425875542ea47ba55fb46355ed855cef6b97e` | 3,652 | session log |

Calibration smoke on the P14s reproduced the documented policies in ~12 s
(chain_1d → 6, stencil_2d → 16); the crossover sweep is on real hardware
(Vega iGPU, AC power). The policy file stays user-local, not committed.

## Code of the thirteenth increment (2026-12-28)

| File | SHA256 | Bytes | Role |
|---|---|---:|---|
| src/vega_compute/fused_chain.py | `1ba792ae1675180072e9d2152d19d998a04a9e8f2034df1f7526d74b8f5f273d` | 2,061 | public 1D chain: serial below 1M, calibrated policy above, pool restored |
| tests/test_fused_chain.py | `8d7295442eea5ba6902c93b064ac3cc8110d15e8bbec674bd577f72db2f90a20` | 3,157 | parity, pool spy, policy resolution, validation matrix |
| docs/history/2026-12-28-increment-13-public-chain-api.md | `35e7d3011b910aa5678992772385b102783b8b8cc35da4f3ba35c9fff92f23de` | 2,276 | session log |

The log hash must be recomputed and updated here after every change to it.
This index does not include the hash of itself.

## Release 0.2.0 — 2026-12-28

The release files are distributed on [PyPI](https://pypi.org/project/vega-compute/0.2.0/#files), not stored in Git. These checksums identify the uploaded files, not a future rebuild.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-28-release-0.2.0.md) | `4d24ef9c43882380c97950682c11ac2e036934c8ae8c3576f2070125a86abb79` | 5,328 |
| `vega_compute-0.2.0-py3-none-any.whl` | `20de8f16e9e070c6535dfc56ae6cd7422e6b4f3270bdc849ba7eab85d0987e65` | 51,108 |
| `vega_compute-0.2.0.tar.gz` | `9df4071208c472194a85b022ee65e16f044e4b3c172ab597a2bf11c2fdfaa11c` | 62,432 |

## Not indexed

- `profiles/` is gitignored: it holds local calibration profiles and
  `lhm-live.json`, an intentionally transient snapshot written by the helper
  (the meaningful sensor readings are already inside the `benchmarks/` JSONs
  under `environment.sensors`).

## Documentation entry points

- Plan and measurements: [plan-and-increment-history.md](history/plan-and-increment-history.md) — sections "Seventh increment"
  (AC power confirmation, validation on a real application), "Eighth
  increment" (real DEM windows, OpenMP protocol sensitivity), "Ninth
  increment" (integration into an external application with explicit opt-in),
  "Tenth increment" (1D passive/default sweeps, 1D policy confirmed) and
  "Eleventh increment" (stage-by-stage OCR profiling on real pages: dominant
  phase = recognition).
- Narrative session logs (what we meant to do, who said what, successes and
  failures):
  [docs/history/2026-12-27-increment-07-thread-tuning-optuna.md](history/2026-12-27-increment-07-thread-tuning-optuna.md),
  [docs/history/2026-12-27-increment-08-real-dem-openmp-wait.md](history/2026-12-27-increment-08-real-dem-openmp-wait.md),
  [docs/history/2026-12-27-increment-09-slope-app-integration.md](history/2026-12-27-increment-09-slope-app-integration.md),
  [docs/history/2026-12-27-increment-10-chain-threads-wait-policy.md](history/2026-12-27-increment-10-chain-threads-wait-policy.md),
  [docs/history/2026-12-27-increment-11-ocr-profiling.md](history/2026-12-27-increment-11-ocr-profiling.md),
  [calibration, 1D crossover and CI](history/2026-12-28-increment-12-thread-policy-gpu-crossover-ci.md),
  [1D API and packaging](history/2026-12-28-increment-13-public-chain-api.md),
  [2D filter results](history/2026-12-28-increment-14-weighted-stencils-posix-monitor.md)
  [OpenCL versus Vulkan with full readback](experiments/2026-12-28-opencl-vs-vulkan.md),
  and [release decisions and verification](releases/2026-12-28-release-0.2.0.md).
- Program usage: [README.md](../README.md).
- Motivation, driver limits and a first local LLM measurement: [why-this-project-exists.md](why-this-project-exists.md).

## Weighted 2D filter (2026-12-28)

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Vulkan crossover](../benchmarks/results/filters/crossover-2d-gpu-p14s.json) | `d7915ff1b920f72173a649537444a27f40259d4ce9856cb8865551ade081ea9c` | 27,553 |
| [Session record](history/2026-12-28-increment-14-weighted-stencils-posix-monitor.md) | `8b0ab4cc8f1d7722cdc1d5f0f413e01a408daf90b0a4e93efdb34c02cee13a8f` | 2,076 |

## 0.3.0 source — experimental machine report and comparison

Both runs were on battery. Hashes use LF. The local HTML and Markdown
are views, not additional sample sets.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Full report, P14s](../benchmarks/results/machine-report/report-full-p14s-battery-2026-12-28.json) | `7bb455d38f6c800112320ffc2e3b77f288311d5efd707573b7ebef96701cf37a` | 61,181 |
| [2048² library comparison, P14s](../benchmarks/results/filters/compare-2048-p14s-battery-2026-12-28.json) | `f0c5bf5c9c46e599be676a8751510db1e9920251c54f4856904dc66dec881282` | 5,863 |
| [Session record](history/2026-12-28-increment-15-filters-report-doctor.md) | `4319eb0ee70ea9d30d9566f2f048dd987ef6ae67eb406d36be65b99f6ffe9ba8` | 6,579 |

## OpenCL versus Vulkan — resident and end-to-end SAXPY

Separate AC sessions with reversed runner order. PyOpenCL is installed in the
local virtual environment only; it is not a package dependency. The process
mode includes fresh Python startup and runtime setup; OS cold-cache state is
not controlled. Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [OpenCL/Vulkan benchmark harness](../benchmarks/opencl_vulkan.py) | `dba4bc038f9a590e34f9f3c9d12a9a6c2a15ee7a2e2aa1ac12b4be7d7d3a02ae` | 11,281 |
| [GPU integration test](../tests/test_opencl_vulkan.py) | `f1ffaf747b8620c9dbe98bfb53eab777daf4183819f1b35c2f4dcd22fd8de52a` | 1,620 |
| [Initial resident session A](../benchmarks/results/opencl-vulkan/opencl-vulkan-p14s-2026-12-28-a.json) | `834e1efd621aadae8f53a3c3a7a1c0fcedbe607755ba041753eb7465e4855494` | 8,168 |
| [Initial resident session B](../benchmarks/results/opencl-vulkan/opencl-vulkan-p14s-2026-12-28-b.json) | `8098d21393864e765d32284358b0cb94403045d87b1d9260a45a68bf15b8a90a` | 8,135 |
| [Per-call upload session A](../benchmarks/results/opencl-vulkan/opencl-vulkan-p14s-2026-12-28-full-a.json) | `8ab6e5c61a838ab9274024467c1418f9f1bd0d2cf6840ac577c15b541d126802` | 12,305 |
| [Per-call upload session B](../benchmarks/results/opencl-vulkan/opencl-vulkan-p14s-2026-12-28-full-b.json) | `32e54e3d8219c10a050d9b25f8fc572a95eb125c8137af01b49e387393119602` | 12,295 |
| [Fresh-process session A](../benchmarks/results/opencl-vulkan/opencl-vulkan-p14s-2026-12-28-cold-final-a.json) | `8b3dbe309c5cb255fbd8a99c92132d8a6da3783136999dbe0bb494e26b4ece6d` | 3,548 |
| [Fresh-process session B](../benchmarks/results/opencl-vulkan/opencl-vulkan-p14s-2026-12-28-cold-final-b.json) | `227e1a576a394056412c1abe1dac9f14c9bda8d6f4bcf33048af17a5ae6b114f` | 3,547 |
| [Session record](experiments/2026-12-28-opencl-vs-vulkan.md) | `b0ad2a7243e2d3e8c75e726dff3cb49ce6f65989afcd5a6df541b2d282807cf9` | 7,120 |

## Release 0.3.0 — 2026-12-28

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.0/#files); the
record lists their checksums. Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-28-release-0.3.0.md) | `3fdab0be21a1328f166273d3428867d46e99a015089859b8664a5a1309c42ad8` | 2,361 |

## Release 0.3.1 — 2026-12-29

Security fix. Files are on
[PyPI](https://pypi.org/project/vega-compute/0.3.1/#files); the record lists
their checksums. Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-29-release-0.3.1.md) | `cee90534c82918245cae0ae4774c68121bfe81df0ae000b3244c74775a5cdbcc` | 2,317 |

## Local LLM timings — 2026-12-29

llama.cpp on AC power; method in [why-this-project-exists.md](why-this-project-exists.md). Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Prompt timings, P14s](../benchmarks/results/llm-igpu/llm-prompt-p14s-ac-2026-12-29.json) | `b29613abb69e06865e89854309c1e9b7a5053225c45bba66a33ec91ed2c00eaf` | 7,816 |

## iGPU trials for local LLMs — 2026-12-29

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) | `281037f370f63b6145ca596065d37d44b480e6e1035871ca2f9387fdf4fef282` | 10,494 |
| [Unpacking script](../benchmarks/igpu_unpack.py) | `82482c308a9f02bd4b19e15ebf6c31426c3f0e62774757f3a39eba9de79e59c5` | 7,788 |
| [Unpacking samples](../benchmarks/results/llm-igpu/igpu-unpack-p14s-ac-2026-12-29.json) | `1bb28ab907dd1a86fd99660ddcbc4fa1b4f927bf0cabdce3e0b73c3c584e6be8` | 5,537 |
| [Unpacking samples, both forms](../benchmarks/results/llm-igpu/igpu-unpack-p14s-ac-2026-12-31.json) | `d0d03b4e6e13652cfedacc8e5a6b7e5cc8309f8166a69b6eb82697aa9c832363` | 16,040 |
| [Peak script](../benchmarks/igpu_peak.py) | `cd566f7a6bc95a0808eee48ae35d41a3a9d57ba28fcb8aea8bedce6c962415db` | 5,806 |
| [Peak samples](../benchmarks/results/llm-igpu/igpu-peak-p14s-ac-2026-12-29.json) | `cd86043591209be322123ed90cdcc85776a292f0337f98e9d2f088624b6fbc5a` | 18,712 |
| [Peak samples, both forms](../benchmarks/results/llm-igpu/igpu-peak-p14s-ac-2026-12-31.json) | `3b837f0cec9114d3c4109547f1762ff288a4cb2a84b43952f1f5d7d53c2f0d66` | 28,909 |
| [Bandwidth script](../benchmarks/igpu_bandwidth.py) | `9c3ebbf8c499e983185589c623b42f3351bd93bceed01a246e334ee2645ab111` | 8,175 |
| [Matmul script](../benchmarks/igpu_matmul.py) | `3237956ff2f554641ebc72c4bd8b54b4d92a5378a5c1c98448d27006b1ee59d9` | 9,838 |
| [Bandwidth samples](../benchmarks/results/llm-igpu/igpu-bandwidth-p14s-ac-2026-12-29.json) | `c9424cac97048f26a302e6ad25eeb6e951961f8bb52a4a9a25109cf443681d2e` | 4,688 |
| [Matmul samples](../benchmarks/results/llm-igpu/igpu-matmul-p14s-ac-2026-12-29.json) | `49cf0564075c7a698776f67b808c8bc5df1d610232d86e458bf2d61a89eea239` | 5,776 |
| [Matmul samples, both forms](../benchmarks/results/llm-igpu/igpu-matmul-p14s-ac-2026-12-31.json) | `5885255e3ff0e8fe9977b4c891698c369834da350feb78c415496bc993701c39` | 11,938 |
| [llama.cpp timings](../benchmarks/results/llm-igpu/llama-vulkan-ops-p14s-ac-2026-12-29.txt) | `e0121d1ab12980ac3ecbd668656d7de19fd90efd7f1eacf673a2749b83be024d` | 7,296 |
| [llama.cpp patch](../benchmarks/results/llm-igpu/llama-mul-mm-whole-sums-b13793.patch) | `dd3e9ff917a2414798f720beaeaaf2399146442aabb9eb61b1b1cdb0609b5ff5` | 2,198 |
| [llama.cpp patch, as proposed](../benchmarks/results/llm-igpu/llama-mul-mm-packed-sums-pr36461.patch) | `6e04d2adaec76228e29ff8b8527aa49ec99d3c91f92afd4edd4240b7d24bf3ea` | 2,154 |
| [llama.cpp larger tile patch](../benchmarks/results/llm-igpu/llama-large-tile-gcn-windows-08bf0f4.patch) | `3dfaddd357a78b07baf23cdda27c56ce351a9cda312aa807410b5f503e798ae9` | 2,267 |
| [Larger tile samples](../benchmarks/results/llm-igpu/llama-prompt-large-tile-p14s-ac-2026-12-31.json) | `7935ec64ebc0a4a275c30555ebca8f4da524f126713cd76d80b89810d087705e` | 2,168 |
| [Prompt comparison script](../benchmarks/llama_prompt_ab.py) | `08083557e78d9994b89c4c47f82e2133a325f999d8c16043b6d19193239e3ad0` | 2,765 |
| [Prompt comparison samples](../benchmarks/results/llm-igpu/llama-prompt-patched-p14s-ac-2026-12-31.json) | `4ff8254febc21e26020d3adec4fd508ad2e8c59e53d84ab9abed5eac241555a1` | 2,512 |

## Repeated filters on AC power — 2026-12-29

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-29-filters-cpu-vs-igpu.md) | `876bbff223c223187065eadbf1378b771ba8e64b23bdf1232eb9a8e54b743816` | 4,230 |
| [compare-1024-p14s-ac-2026-12-29-kernel2-steps1](../benchmarks/results/filters/compare-1024-p14s-ac-2026-12-29-new-stencil-kernel-steps1.json) | `1287730168570c240b9a10a130f5c0e091ed60543d5b542fae6282b0399dd62a` | 7,405 |
| [compare-1024-p14s-ac-2026-12-29-kernel2-steps16](../benchmarks/results/filters/compare-1024-p14s-ac-2026-12-29-new-stencil-kernel-steps16.json) | `1e2930420049461538a4e2f4176a2ab25f805bcbc822fa18dc820568525931e3` | 7,566 |
| [compare-1024-p14s-ac-2026-12-29-kernel2-steps4](../benchmarks/results/filters/compare-1024-p14s-ac-2026-12-29-new-stencil-kernel-steps4.json) | `9899335f0ed846ed18913a2d0f63411d0b41fd837938e794f873c1269707e0da` | 7,454 |
| [compare-2048-p14s-ac-2026-12-29-kernel2-steps1](../benchmarks/results/filters/compare-2048-p14s-ac-2026-12-29-new-stencil-kernel-steps1.json) | `55b18ce7a70d69837a6fa125275f2fc7b0819257f3c263b86035bc7a6f9dbe5d` | 7,477 |
| [compare-2048-p14s-ac-2026-12-29-kernel2-steps16](../benchmarks/results/filters/compare-2048-p14s-ac-2026-12-29-new-stencil-kernel-steps16.json) | `4827054ef96d56d530f7eee4f94b9d38115b2aa8d43ba925f112dd9e155b342f` | 7,675 |
| [compare-2048-p14s-ac-2026-12-29-kernel2-steps4](../benchmarks/results/filters/compare-2048-p14s-ac-2026-12-29-new-stencil-kernel-steps4.json) | `787e2a30302f39e0c017f10a5d4de90d56d065c2236792ad9bb6ff9593d9b0a1` | 7,594 |
| [compare-4096-p14s-ac-2026-12-29-kernel2-steps1](../benchmarks/results/filters/compare-4096-p14s-ac-2026-12-29-new-stencil-kernel-steps1.json) | `ecbd0e420e228b06841867f6c6d7f6bd480bae4e8593614a4d4db57ddfe438b6` | 7,624 |
| [compare-4096-p14s-ac-2026-12-29-kernel2-steps16](../benchmarks/results/filters/compare-4096-p14s-ac-2026-12-29-new-stencil-kernel-steps16.json) | `9ed9cd617b97a28eed8f2b142c3e6785d2c2d63d2f4387f5efaf95748e733342` | 7,804 |
| [compare-4096-p14s-ac-2026-12-29-kernel2-steps4](../benchmarks/results/filters/compare-4096-p14s-ac-2026-12-29-new-stencil-kernel-steps4.json) | `f9a8132d44c6c177b8bc4f4efede3a2a9e619e2492f65b3c766cc4294506b88f` | 7,695 |
| [stencil-p14s-ac-2026-12-29-16a](../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-16a.json) | `398d31af596cee5eba9bcc6fcab4d905564217431e72e7afb76a398a0cb789aa` | 64,999 |
| [stencil-p14s-ac-2026-12-29-16b](../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-16b.json) | `6b8a996cb71e6be95e9eac2ec8601298fc3895e7e8db2fd38fc349eca810080a` | 64,979 |
| [stencil-p14s-ac-2026-12-29-8a](../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-8a.json) | `0fdb7e7074e84a996861ba63ec8ebf1508db5c2296f5626bf82f02f63857371d` | 64,969 |
| [stencil-p14s-ac-2026-12-29-8b](../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-8b.json) | `01ee3ac24b197dcc3c66383b871a707777563989600c77a6249f62e8e2cf179a` | 65,000 |
| [compare-1024-p14s-ac-2026-12-29-steps1](../benchmarks/results/filters/compare-1024-p14s-ac-2026-12-29-old-stencil-kernel-steps1.json) | `a00b0f666749dea4af46dbac11724b9068a92cb618000e3298e6fe373696974f` | 7,432 |
| [compare-1024-p14s-ac-2026-12-29-steps16](../benchmarks/results/filters/compare-1024-p14s-ac-2026-12-29-old-stencil-kernel-steps16.json) | `688270fe90ca380a811821856659a89275d3136d2909cc2fd337e97357f60cd4` | 7,593 |
| [compare-1024-p14s-ac-2026-12-29-steps4](../benchmarks/results/filters/compare-1024-p14s-ac-2026-12-29-old-stencil-kernel-steps4.json) | `eaadd31098ac6d2f7b731d67bc088e7f0899b625393077cc9cd243c8d5bb218a` | 7,483 |
| [compare-2048-p14s-ac-2026-12-29-steps1](../benchmarks/results/filters/compare-2048-p14s-ac-2026-12-29-old-stencil-kernel-steps1.json) | `75ce6c7f442f1b33f657b88a9dbea343539c7c4e14249531809a8a1bc9b7f5ef` | 7,502 |
| [compare-2048-p14s-ac-2026-12-29-steps16](../benchmarks/results/filters/compare-2048-p14s-ac-2026-12-29-old-stencil-kernel-steps16.json) | `a4981051a7d2f74faba2e79d81be926761fb938bfda4f821fd002f1653124d4b` | 7,703 |
| [compare-2048-p14s-ac-2026-12-29-steps4](../benchmarks/results/filters/compare-2048-p14s-ac-2026-12-29-old-stencil-kernel-steps4.json) | `776fb49d634a2173931bf79092c31c9de62adb63eee2be457ac8056c128b5532` | 7,617 |
| [compare-4096-p14s-ac-2026-12-29-steps1](../benchmarks/results/filters/compare-4096-p14s-ac-2026-12-29-old-stencil-kernel-steps1.json) | `ba7def1dbba2d5ae09d8de8796c5d064c29b68d4ac73f9d11dfeeafd2f707c2e` | 7,636 |
| [compare-4096-p14s-ac-2026-12-29-steps16](../benchmarks/results/filters/compare-4096-p14s-ac-2026-12-29-old-stencil-kernel-steps16.json) | `df7824ccd1d8bbb979676099912021df03dd8134c1177fd936304b3c4e511075` | 7,804 |
| [compare-4096-p14s-ac-2026-12-29-steps4](../benchmarks/results/filters/compare-4096-p14s-ac-2026-12-29-old-stencil-kernel-steps4.json) | `e8a343d283d92d801dd2efdbf35c076ea6b11b61148f5e5223995ebfda8a40ef` | 7,722 |

## Release 0.3.2 — 2026-12-29

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.2/#files). Hashes
use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-29-release-0.3.2.md) | `34f6cb24318973e70a987b5d271614520246d581a057ec39550dfdb444d3f346` | 1,655 |

## Test coverage — 2026-12-29

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-29-test-coverage-ci-gpu.md) | `d167fa1f8423c728e5a30894f2f014787b1e42f1985814fe6e51b8b03cf77057` | 1,545 |
| [Software adapter hook](../tests/software_gpu/sitecustomize.py) | `7d0679956e5be565295a3890863f4ae309d8b0e264d31a7f5fdd9ea8b7b952da` | 634 |

## Slope kernel — 2026-12-29

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-29-slope-kernel-speedup.md) | `b2f81e2d905d786ff6dbbc5e61ce645aa30a446a805df588d0961f06e2b1529a` | 2,015 |
| [A/B script](../benchmarks/slope_ab.py) | `80ef1c6c3fb6d896ffd993b15588ca968621ca689487e039cd7ebd2f5b2b6e29` | 2,435 |
| [slope-ab session a](../benchmarks/results/slope/slope-ab-p14s-ac-2026-12-29-a.json) | `19581cf848ed0948e4e4e2b5b1e74ec31b42101b3141152458ed87cf04023797` | 7,600 |
| [slope-ab session b](../benchmarks/results/slope/slope-ab-p14s-ac-2026-12-29-b.json) | `5926b874df8c7e0441fb3e0d1554996ccdf57df01b02d3c5707bdc344e8b5e13` | 7,626 |

## Release 0.3.3 — 2026-12-29

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.3/#files). Hashes
use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-29-release-0.3.3.md) | `fb1045c5257f43b7591091ddc209de25f1f87d91e0d9853189caf133b4601fb3` | 1,743 |

## Release 0.3.4 — 2026-12-30

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.4/#files). Hashes
use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-30-release-0.3.4.md) | `eeca19e43384126869017065a7499a8dc3ccd8df47bc2a741b90cb013c8118cc` | 1,813 |

## Release 0.3.5 — 2026-12-31

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.5/#files). Hashes
use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-31-release-0.3.5.md) | `351956387812ece92e793d4981afb8603c05dd8c82371000a1148607f3df093c` | 2,065 |

## Release 0.3.6 — 2026-12-31

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.6/#files). Hashes
use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-31-release-0.3.6.md) | `782607759d025ad7c2d38099a9082df00be5df67f271d7c22447487579fc226b` | 2,193 |

## Reused output memory — 2026-12-31

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-31-recycled-output-memory.md) | `249dffebd62d0d88dff4f66e29627a0c8682022e3bdf8b1997d43f11c80caa5a` | 3,595 |
| [Raw samples, Windows, session a](../benchmarks/results/filters/recycled-memory-p14s-ac-2026-12-31-a.json) | `f7a85406218416a69acecd543c2d0a65f73bc2de88f94d934056a843a744b304` | 107,494 |
| [Raw samples, Windows, session b](../benchmarks/results/filters/recycled-memory-p14s-ac-2026-12-31-b.json) | `954bce0a2ffeec60db67e53f0e0ebba7ca7a557ad7ae0ebbb550a70a1c831864` | 108,555 |
| [Raw samples, Linux in WSL2](../benchmarks/results/filters/recycled-memory-p14s-wsl2-ac-2026-12-31.json) | `41b0c43801235bfd4a7a3876b6cc595b9de0d24ff9670ec977bb0aba0430f95a` | 107,769 |
| [Raw samples, Linux in WSL2, small grids](../benchmarks/results/filters/recycled-memory-small-p14s-wsl2-ac-2026-12-31.json) | `3681690f5cad35b41f96d246470a8958e9c6136d04aa3ddb5fa7f9b2c96bf5a3` | 368,192 |

## Release 0.3.7 — 2026-12-31

Files are on [PyPI](https://pypi.org/project/vega-compute/0.3.7/#files). Hashes
use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Release record](releases/2026-12-31-release-0.3.7.md) | `903d0717a7b44a1de39d2fdee8ca1fb68665285acaf4788d7064eefaf4325a69` | 1,935 |

## Base-install smoke check

The CI base-install matrix installs without extras, verifies they remain lazily
unavailable, and runs the public benchmark API.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Smoke test](../tests/base_install_smoke.py) | `18ff46834ece2fe165926c4fbf2ea10b607a0a86751a350638a0f17855c54ed2` | 603 |

## External references

URLs cited in the plan and the log:

- https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
- https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getsystempowerstatus
- https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimes
- https://numba.readthedocs.io/en/stable/developer/caching.html
- https://numba.readthedocs.io/en/stable/user/threading-layer.html
- [Numba parallel loops and fast math](https://numba.readthedocs.io/en/stable/user/performance-tips.html)
- [WebGPU timing](https://webgpufundamentals.org/webgpu/lessons/webgpu-timing.html)
- [WebGPU resource usage](https://gpuweb.github.io/gpuweb/#resource-usages)
- [WGSL floating-point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation)
- [wgpu queue](https://docs.rs/wgpu/latest/wgpu/struct.Queue.html)
- [PyOpenCL memory mapping and transfers](https://documen.tician.de/pyopencl/runtime_memory.html)
- [NumPy output buffers](https://numpy.org/doc/stable/reference/ufuncs.html)
- [NumPy frombuffer](https://numpy.org/doc/stable/reference/generated/numpy.frombuffer.html)
- [TIFF 6.0](https://download.osgeo.org/libtiff/doc/TIFF6.pdf)
- [Linux CPU counters](https://man7.org/linux/man-pages/man5/proc_stat.5.html)
- [Linux power supply class](https://docs.kernel.org/power/power_supply_class.html)

Tools installed during these sessions: winget id
`LibreHardwareMonitor.LibreHardwareMonitor`, version 0.9.6.

## Stencil taps trial — 2026-12-30

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-30-stencil-taps-per-pass.md) | `ea8d3b4cd6adc5d0b10fb231832fb1fb587a7f0a32b5cb018174aead75e17774` | 2,390 |
| [A/B script](../benchmarks/stencil_taps_ab.py) | `6bb17539036aa80d82f4d17781c8727fbd6509cd9c81a6a550f4238194dd35de` | 8,741 |
| [Raw samples](../benchmarks/results/stencil-taps/stencil-taps-p14s-ac-2026-12-30.json) | `5eecb9625df82e58bbfa7eff1e80fca7d2086c3887918df61fa7e6667adcda14` | 116,005 |

## Thread count trial — 2026-12-30

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-30-cpu-thread-counts.md) | `ff83ef3dfb493e4907c56cee5ec4fc2e6eaaa9fbdc79858cb4d68d8e96e87cdb` | 1,954 |
| [A/B script](../benchmarks/threads_ab.py) | `0726a441d6b93fb0ab5c54c2a507fb46a2266bd17823083bb0812f216e5c8396` | 3,427 |
| [Raw samples, session a](../benchmarks/results/threads/threads-ab-p14s-ac-2026-12-30-a.json) | `cd3458931f5bf2b930f04285474c386f2b87789809cd77cd77d008ca257fda6d` | 37,980 |
| [Raw samples, session b](../benchmarks/results/threads/threads-ab-p14s-ac-2026-12-30-b.json) | `6db47a7981c817a5155fd799cbec7af110151eb6eb38b0f61a18d80b92fde12b` | 37,108 |

## Shared-memory filter trial — 2026-12-30

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-30-igpu-shared-memory-filters.md) | `6d73977820819bfc2b97f7a2a9b40e2c1624e07a8f4dfcaa1993ce8bb633f2bd` | 6,563 |
| [Script](../benchmarks/stencil_shared.py) | `b9bc917851b25141df3702ef5844eae65670686e858e5627085c10f1b41ed420` | 8,653 |
| [Raw samples, session a](../benchmarks/results/filters/stencil-shared-p14s-ac-2026-12-30-a.json) | `d1559319673950cedb92be2189f5eaebe356937b3aa6cde9343fa58334aaf061` | 28,286 |
| [Raw samples, session b](../benchmarks/results/filters/stencil-shared-p14s-ac-2026-12-30-b.json) | `f45ac66b3baddeae240a5e630aa0188477e63b22177d040fba0f21b0a0b64f7d` | 16,743 |
| [Package comparison script](../benchmarks/stencil_gpu_ab.py) | `7619ef726cd0cbbb47919967fd44706baccb3355999cdaf4b95f79b15fc4c27f` | 4,352 |
| [Package samples, session a](../benchmarks/results/filters/stencil-gpu-ab-p14s-ac-2026-12-30-a.json) | `e989f471fe9b7568148655a92714f430a798983727951b89c9b827231fea5b5e` | 29,389 |
| [Package samples, session b](../benchmarks/results/filters/stencil-gpu-ab-p14s-ac-2026-12-30-b.json) | `fd5c9cfc8ed7e47d89ea690ac98251edcadc8456883b36e4e6ff714678660e3b` | 29,306 |

## Slope arctangent trial — 2026-12-30

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-30-slope-vectorized-arctangent.md) | `6e1bde99c4a34d1152eb6e379c90353727db512acb722a8a30c433377062f6ca` | 5,321 |
| [Script](../benchmarks/slope_atan_ab.py) | `451545be90efe0a754250d017336130fac070c4aecb35b1d183b21bde13c2ac1` | 5,350 |
| [Raw samples, session a](../benchmarks/results/slope/slope-atan-p14s-ac-2026-12-30-a.json) | `e5366b6c8ea6591c34c93dca309c532421b92689b771ea6da94d2dbaedbc8409` | 21,873 |
| [Raw samples, session b](../benchmarks/results/slope/slope-atan-p14s-ac-2026-12-30-b.json) | `d9c14fa525834c26a35d7eac579b076e3828ee9b187e74f346caf6ad613164e8` | 21,713 |
| [Allocation script](../benchmarks/output_allocation.py) | `d97a37d0b4aa78e762d1196d303941e1727a7fbcab51bcf3ef33f43d43b5a70c` | 2,632 |
| [Allocation samples, session a](../benchmarks/results/slope/output-allocation-p14s-ac-2026-12-30-a.json) | `4aa8ef9d45d2319193228c1dbb1ebbcc0b6ad5283159981bfb06e820f2531233` | 55,325 |
| [Allocation samples, session b](../benchmarks/results/slope/output-allocation-p14s-ac-2026-12-30-b.json) | `df501deb35bb9312d30942711a74a9c4f76b5011116d3a07d06d73ae1eaecf7e` | 54,979 |
| [Complete calls, session a](../benchmarks/results/slope/slope-integrated-p14s-ac-2026-12-30-a.json) | `853f69d66e3ae50d5012a630050a0ad9ca5d9820496afca41bc7f177b0ea46ae` | 7,581 |
| [Complete calls, session b](../benchmarks/results/slope/slope-integrated-p14s-ac-2026-12-30-b.json) | `df0ab7d68cea75f3b2918554f7c8ea37a79c8d67203007007e34d42ac1e61cff` | 7,586 |
| [Fixed version against 0.3.4](../benchmarks/results/slope/slope-degrees-vs-0.3.4-p14s-ac-2026-12-30.json) | `27eab8aa933dba0801d9d3bda27662630915a4194eda90f474342363b199f0a9` | 7,580 |
| [Fixed version against the first](../benchmarks/results/slope/slope-degrees-vs-first-p14s-ac-2026-12-30.json) | `cdda5bead50d0df350eb346a107b90f0bf7ca9063a0eb0515493ac33af90927f` | 7,575 |

## Waiting CPU threads trial — 2026-12-31

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-31-waiting-cpu-threads-slow-the-igpu.md) | `ba13a29d5efc941d35a3067454020090559c5f614025416776136ba672c4d541` | 3,885 |
| [Script](../benchmarks/wait_policy.py) | `ead6d4eaabe141d256995bea4c7e9fd07f73a59af5cd55bb8ec5489314872b9d` | 3,844 |
| [Raw samples, session a](../benchmarks/results/filters/wait-policy-p14s-ac-2026-12-31-a.json) | `e384551b21ba29b57a2da7677169b8a9a3a09b2c6d8cf3b7d843a8cce1741ee2` | 106,875 |
| [Raw samples, session b](../benchmarks/results/filters/wait-policy-p14s-ac-2026-12-31-b.json) | `f1d7161f347b576ad74779d499ed148cc2792ecec24afa57198bb5a2a3e39668` | 107,824 |

## CPU and iGPU together, block bootstrap — 2026-12-31

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-31-cpu-and-igpu-together.md) | `f4227e0dddc2bbe661c3726b51642c3bb94d25f94150612ab419684214083c0e` | 2,662 |
| [Script, together](../benchmarks/cpu_gpu_together.py) | `04fc29941f1d7949938bbcff5ec93a933e2a686f27ce6873229f86b2de942e7e` | 5,379 |
| [Raw samples, session a](../benchmarks/results/together/cpu-gpu-together-p14s-ac-2026-12-31-a.json) | `382064fdc45696c6d8fb95823e9a3e5f146dbee9f946960bdeae5347c689e7a9` | 1,860 |
| [Raw samples, session b](../benchmarks/results/together/cpu-gpu-together-p14s-ac-2026-12-31-b.json) | `82538adf80658e205f40883959da4cfdc463e06b9cccee3055a62479d0e2c263` | 1,857 |
| [Script, bootstrap](../benchmarks/bootstrap_ab.py) | `088f8ecbdeb9acc21969c9a5d421f8570ac06e2d2dbac202eeadf5d701685d9f` | 2,622 |
| [Raw samples, bootstrap](../benchmarks/results/bootstrap/bootstrap-p14s-ac-2026-12-31.json) | `15717105dd91300bf9be13089b0991580a926baba310db440a10a5d1e5e4e0ca` | 1,386 |

## CPU tiles and direct writes — 2026-12-31

Hashes use LF.

| Artifact | SHA256 | Bytes |
|---|---|---:|
| [Session record](experiments/2026-12-31-cpu-tiles-and-direct-writes.md) | `5f3fa8a22230205dbc1388134f330fa2dba8d56bdc820cd61473254195a57332` | 4,738 |
| [Script, before and after](../benchmarks/cpu_memory_ab.py) | `10dd2e4ecb71eb696fe7574e979b177304274f78a00cc454d997316c02181246` | 4,622 |
| [Raw samples, session a](../benchmarks/results/filters/cpu-memory-ab-p14s-ac-2026-12-31-a.json) | `66d96a650ae28b493dc38d0fd19ebfafdfd494bbe2b17f2333b261d74e04d49e` | 98,912 |
| [Raw samples, session b](../benchmarks/results/filters/cpu-memory-ab-p14s-ac-2026-12-31-b.json) | `393e99a1cd56478da9a7422ba533d5ddb65947e7c154f1cc9215413792e7e181` | 98,029 |
| [Script, against the iGPU](../benchmarks/tiles_vs_igpu.py) | `8393c4fcc36e6afe465def1f65d8950ad311b0f50439f0758281e6d834d13cb1` | 1,707 |
| [Raw samples, iGPU a](../benchmarks/results/filters/cpu-tiles-vs-igpu-p14s-ac-2026-12-31-a.json) | `52d293b7e21de5e588d8d0fbdfda2ef50dc5985b1797188f564ae2af945a0f31` | 1,708 |
| [Raw samples, iGPU b](../benchmarks/results/filters/cpu-tiles-vs-igpu-p14s-ac-2026-12-31-b.json) | `55cc1cb4146af8ebe0a9e4c3f4c2722eff3c68cedd76306cbce303e2cb1821a2` | 1,700 |
