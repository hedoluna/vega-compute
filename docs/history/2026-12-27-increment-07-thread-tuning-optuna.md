# Session log — seventh increment (2026-12-27)

Session run on the P14s (Ryzen 7 PRO 4750U, Windows build 10.0.26200),
repository `C:/dev/vega-compute`, branch `main`, no commits made (forbidden
without an explicit request). The technical record of the measurements is in
[plan-and-increment-history.md](plan-and-increment-history.md), section "Seventh increment" with the subsections
"AC power confirmation" and "Validation on a real application". This document
tracks what we meant to do, who said what, what worked and what didn't, so the
work can resume without re-reading the conversation.

## Operator requests and outcomes

1. "Proceed with open step 1: more thread-sweep reps with power and thermal
   logging. if you need to search parameters and other optimizations remember
   to use optuna".
   Outcome: completed. 27-rep A/B calibration (reversed order), session
   `environment` monitor (AC/battery, load, sensors), new module
   `vega_compute.tune` with Optuna 5.1.0 and a 30-trials-per-shape TPE search.
   Sessions run on battery (69% → 66%): stable within themselves, but with
   levels varying 10–15% across sessions; no reproducible winner. Declared
   exploratory in PLAN.
2. "I plugged in the AC adapter and now maybe you can start
   LibreHardwareMonitor yourself: repeat the sessions per method". Outcome:
   completed with a caveat. LHM 0.9.6 installed via winget and started with
   elevation; the WMI namespace `root/LibreHardwareMonitor` was NEVER
   published by the GUI (initial assumption false). Thermal readings obtained
   with the new elevated helper `benchmarks/lhm_live.ps1` (loads
   `LibreHardwareMonitorLib.dll` + the WinRing0 driver), which writes a JSON
   snapshot read by `monitor.lhm_snapshot_reader` via `--snapshot`. Valid
   sensors: temperature "Core (Tctl/Tdie)", power "Package". AC-power sessions
   repeated for both methods.
3. "Ok, now validate the thread policy on a real application, but first check
   the mouse because since you installed LHM it no longer moves when I try to
   move it". Outcome: mouse NOT restored (see the incident); validation
   completed on `calculate_slope` from an external application with a decisive
   outcome: the 6-thread policy of the 1D chains does not transfer (the real
   workload prefers 12–16 threads, stable in A/B, 4.5–8.5× over NumPy).
4. "how long is left? is there an ETA? what time will we finish? what are we
   doing now?" at 22:35. Answer: scouts at work on the three projects, ETA
   23:00–23:15.
5. This documentation request.

Answers collected via forms (the question tool): first form — TrackPoint
doesn't move, external mouse doesn't move, reboot refused; second form —
pointer still dead, hibernation refused, classic reboot refused. The "keep or
uninstall LHM" question went unanswered (the form was rejected by the tool
because of a disallowed check): the default advice given stands — package
kept, GUI never started again on this machine, CPU-only helper only for the
temperatures.

## What worked

- `src/vega_compute/monitor.py`: power (`GetSystemPowerStatus`), load
  (`GetSystemTimes`), synchronous monitor or separate thread, non-finite
  reads discarded, reader errors counted without propagation.
- `src/vega_compute/tune.py`: seed-deterministic TPE search, Numba mask
  restored on every trial even on error, extra `tune = ["optuna==5.1.0"]`.
- Sensor reads via a snapshot file with a freshness check (10 s) and
  PowerShell 5.1 BOM handling (`utf-8-sig`).
- AC-power sessions with active sensors: conditions logged in every report
  (66 °C mean, 75 °C max, 10.4–10.5 W package), reproducible winners.
- Validation on real code: `benchmarks/validate_slope.py` extracts
  `calculate_slope` verbatim via AST (external application commit b9f49a0)
  without running rasterio/shapely/scipy; the fused kernel is numerically
  within 1e-6/1e-5 (max error 7.6e-06, one FP32 arctan ulp).
- Final suite: 107 tests (from 92 at the start of the day), Ruff check/format
  clean, Pyright 0 errors, `pip check` clean.

## What didn't work

- The assumption that the LHM GUI publishes the WMI namespace: false on this
  installation; queries returned "Invalid namespace".
- Pointing-interface incident: after LHM use (GUI polling the mainboard/EC),
  TrackPoint and touchpad locked with healthy PnP devices, clean system log,
  normal CPU load — an EC lock typical of ThinkPads. An elevated
  disable/enable cycle of the devices was run with no effect. Recovery
  possible only with a power cycle; the operator deferred both hibernation
  and reboot (twice). Status: pointer non-functional at the end of the
  session.
- Battery sessions: unstable absolute levels (10–15%) and non-reproducible
  winners; replaced by the AC-power sessions for decisions.
- Measurement artifact: the NumPy baseline worsens in child processes at
  12/16 threads (13.8 → 22.4 ms on 1024², both sessions), consistent with
  active OpenMP waiting; to be separated into a neutral process or run with
  `OMP_WAIT_POLICY=PASSIVE`.
- Implementation errors fixed in flight: duplicated lines in the PLAN/README
  catalog from repeated insertions (fixed), the `list(args.threads)` bug on
  the harness parent, the tuple merge in the child, the non-covariant
  `Reader` type, ruff violations (S102 with a justified noqa, I001,
  S110/BLE001) and a Pyright error on `compile(segment)`, all resolved; suite
  green at the end of the work.
- The last form question "LHM keep or uninstall" went unanswered (see above):
  decision deferred to the operator.

## Recorded decisions

- No universal thread policy. 1D chains without reuse: 6 threads at 8.39M
  elements, 1–4 at 1.05M (AC power only). The external application's real 2D
  stencil: 12 threads up to 4.19M elements, 16 at 16.78M — to be confirmed on
  real DEMs and in `analyze_river` before integrating into a single caller
  with an option that can be turned off.
- Measurement regimes are not comparable with each other: full rotation vs
  consecutive blocks (gap up to 25% at equal thread counts); Optuna measures
  the dedicated regime, calibration the rotation one.
- LHM: GUI banned on this machine; thermal measurements only via the
  CPU-only `benchmarks/lhm_live.ps1` with a snapshot file.
- Comparisons only with AC power connected; battery sessions remain
  exploratory.

## Reusable lessons

- Thread policies are workload-shape specific: 1D streaming and 2D stencil
  hit different walls (row reuse vs the bandwidth wall).
- Always measure with the power source logged; on battery the winners are
  not reproducible on this machine.
- AST-based extraction: run other projects' real code without importing
  their dependencies, keeping the measurement venv minimal.
- On ThinkPads do not poll the EC/mainboard (the LHM GUI or similar): risk
  of input lock; the CPU-only helper caused no problems in the observed use.
- The type versions of the `Reader` alias require a covariant `Mapping` that
  admits `None`; on Windows, `sys.platform` inside functions generates
  static Pyright hints (acceptable, CLI stays at 0).

## Environment and observed versions

NumPy 2.5.5, Numba 0.68.1 (OpenMP layer, 8 initial threads, maximum 16),
wgpu 0.33.0, Optuna 5.1.0, LibreHardwareMonitor 0.9.6 (winget id
`LibreHardwareMonitor.LibreHardwareMonitor`), PowerShell 7.7.1 present, venv
created with Python 3.13 as per the README. Battery: 69% → 66% (battery
phase), 76% → 78% charging (AC power phase).

## External references cited in PLAN

- [TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
- [GetSystemPowerStatus](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getsystempowerstatus)
- [GetSystemTimes](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimes)
- [Numba caching](https://numba.readthedocs.io/en/stable/developer/caching.html)
- [Numba threading layer](https://numba.readthedocs.io/en/stable/user/threading-layer.html)

## Agreed next steps

1. Power cycle to restore pointing (hibernation recommended; the operator's
   choice).
2. Confirm the 12/16-thread policy on real DEMs in `analyze_river`, then
   integration into a single caller with an explicit option.
3. Still open from PLAN: DirectML OCR profiling on real pages; cold selector
   measurements and shape-switch costs; further thread-sweep reps only if a
   final 1D policy is needed.
