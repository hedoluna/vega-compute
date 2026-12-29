# OpenCL versus Vulkan SAXPY — 2026-12-28

## Question and protocol

The P14s exposed one AMD OpenCL GPU (`gfx90c`) and one Vulkan adapter for
its integrated Radeon graphics. This experiment compared a single FP32 SAXPY
operation, `z = 1.25*x + y`, with the same deterministic inputs and the inputs
already resident on each device. It is not a comparison of upload paths.

Two separate Python processes ran 16 measured repetitions per size, with the
candidate order reversed in session B. Each runner had one untimed warm-up.
The timed GPU call includes one dispatch and a complete result made available
as an owning NumPy array:

- OpenCL copy: blocking `enqueue_copy` of the full output.
- OpenCL mapped: blocking map of an `ALLOC_HOST_PTR` output, full NumPy copy,
  then unmap before the timer stops.
- Vulkan: synchronized `queue.read_buffer` of the full output followed by the
  NumPy copy used by the existing SAXPY runner.
- NumPy is included as a host reference, not as the GPU comparison target.

Device/context creation, OpenCL compilation, input allocation/upload and warmup
are outside timed samples. These are warm host-wall-time measurements, not
process-cold or kernel-only timings. Inputs and outputs were verified against
the NumPy reference; every recorded maximum absolute error is zero. No
LibreHardwareMonitor temperature or power snapshot was active; the system
power API reported AC connected and battery at 100% in both reports.

Runtime: Python 3.13, NumPy 2.5.5, PyOpenCL 2026.1.5; OpenCL AMD-APP 2.0,
driver 3584.0 (PAL,HSAIL), device gfx90c; wgpu 0.33.0, Vulkan driver
26.12.1, adapter Radeon PRO Graphics. PyOpenCL was installed into the local
virtual environment for this experiment only; it is not a project dependency
or package extra.

## Medians

Times are milliseconds; each cell is session A / B. Parentheses show the
mapped OpenCL change relative to Vulkan: `(OpenCL_mapped / Vulkan - 1) × 100`.

| Elements | NumPy | OpenCL copy | OpenCL mapped + host copy | Vulkan full readback | Mapped vs Vulkan |
|---:|---:|---:|---:|---:|---:|
|1,048,576|2.921 / 2.252|3.476 / 3.234|3.101 / 2.734|5.603 / 4.684|-44.7% / -41.6%|
|4,194,304|11.781 / 8.013|10.886 / 9.113|8.486 / 6.558|15.852 / 11.467|-46.5% / -42.8%|
|8,388,608|16.106 / 15.849|15.148 / 16.040|11.147 / 11.213|20.814 / 19.640|-46.4% / -42.9%|

The mapped OpenCL path beat Vulkan in both sessions at every tested size and
beat OpenCL's blocking-copy path as well. NumPy remained faster at 1M; mapped
OpenCL beat NumPy at 4M and 8M in both runs. The direction is consistent after
reversing candidate order. The absolute session medians shifted, so these
results are evidence for this exact device, driver, runtime, SAXPY and resident
input protocol only.

## Decision and limits

This answers the planned contained trial positively: **OpenCL merits a further
prototype on the P14s for this resident-input SAXPY workload with complete
readback.** It does not justify a general OpenCL backend or an automatic
selector. The OpenCL mapped buffer may use unified memory, but the experiment
does not establish whether the driver performs physical copies or characterize
other allocations. Next, if broader adoption is considered, repeat with a
real workload and include its input movement, process startup, compilation,
and end-to-end call. Keep OpenCL as an experiment-only dependency until then.

Command used:

```powershell
.venv\Scripts\python.exe benchmarks\opencl_vulkan.py --reps 16 --output benchmarks\opencl-vulkan-p14s-2026-12-28-a.json
.venv\Scripts\python.exe benchmarks\opencl_vulkan.py --reps 16 --reverse --output benchmarks\opencl-vulkan-p14s-2026-12-28-b.json
```

## Follow-up — full input transfers and fresh-process startup

The harness now measures both steady input-resident calls and calls that upload
both FP32 inputs on every invocation. It also has a fresh-process mode: the
parent times launch through child validation and receipt of a small JSON result.
Each child generates the same seeded arrays; GPU paths discover/create the
device, build their kernel/pipeline, upload inputs, dispatch, read back the
entire result and compare it with NumPy. Process mode includes interpreter and
module startup; OS file-cache coldness is not controlled. These timings are
not a literal application wall time if the application already owns its input
arrays or keeps a device context alive.

Both sessions used AC power and 14 complete rotations for per-call paths,
reversing runner order in B. Process mode used 9 samples, two sizes and
reversed order in B. Maximum absolute error was zero for every runner.

### Input upload included in each call

Median milliseconds A / B:

| Elements | NumPy | OpenCL copy | OpenCL mapped + host copy | Vulkan |
|---:|---:|---:|---:|---:|
|1,048,576|2.124 / 2.131|5.008 / 5.045|4.798 / 4.848|6.481 / 6.857|
|4,194,304|7.974 / 7.879|17.565 / 15.775|15.047 / 13.935|17.211 / 17.109|
|8,388,608|15.818 / 16.116|28.355 / 29.437|24.255 / 25.160|31.028 / 31.059|

OpenCL mapped beat Vulkan by 12.6–29.3%; the OpenCL copy path was 5.2–26.4%
faster except one 4M A sample, where it was 2.1% slower. NumPy was faster than
both GPU paths at all three sizes. The resident-input result therefore does
not translate into a faster full call than NumPy for this SAXPY.

### Fresh process through complete result

Median milliseconds A / B; these include Python process startup, imports,
input generation, backend initialization/compilation, full input movement and
readback, and parent-side JSON receipt:

| Elements | NumPy process | OpenCL process | Vulkan process |
|---:|---:|---:|---:|
|1,048,576|0.384 / 0.382|0.856 / 0.871|1.719 / 1.745|
|8,388,608|0.523 / 0.519|1.054 / 1.056|1.920 / 1.921|

No OpenCL integration or automatic backend selection is justified by these
measurements: NumPy wins both tested end-to-end paths and all tested sizes.
OpenCL is faster than Vulkan here, but this is one synthetic operation and
does not establish performance for a user application. A real application
workload remains untested; pursue that only for a concrete workload before
considering a production OpenCL backend.

Commands:

```powershell
.venv\Scripts\python.exe benchmarks\opencl_vulkan.py --include-transfers --reps 14 --output benchmarks\opencl-vulkan-p14s-2026-12-28-full-a.json
.venv\Scripts\python.exe benchmarks\opencl_vulkan.py --include-transfers --reps 14 --reverse --output benchmarks\opencl-vulkan-p14s-2026-12-28-full-b.json
.venv\Scripts\python.exe benchmarks\opencl_vulkan.py --process-startup --sizes 1048576 8388608 --reps 9 --output benchmarks\opencl-vulkan-p14s-2026-12-28-cold-final-a.json
.venv\Scripts\python.exe benchmarks\opencl_vulkan.py --process-startup --sizes 1048576 8388608 --reps 9 --reverse --output benchmarks\opencl-vulkan-p14s-2026-12-28-cold-final-b.json
```

The optional hardware test is `tests/test_opencl_vulkan.py` and is marked
`gpu`; CI excludes GPU-marked tests because its adapters are not guaranteed.
The standard PyOpenCL transfer API is documented at
[PyOpenCL runtime memory](https://documen.tician.de/pyopencl/runtime_memory.html).
