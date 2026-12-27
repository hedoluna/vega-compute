# Session log — tenth increment (2026-12-27)

Rerun of the 1D sweep under passive wait and the libgomp default, per the
open item from the eighth/ninth increment. Operator request: "proceed with
the 1D thread sweep rerun under passive and default protocols".

## What we meant to do

The 1D policy (6 threads at 8,388,608 elements) had been measured only with
an active OpenMP wait. The eighth increment showed the protocol can flip the
gradient on the 2D chain: the 1D policy needed reconfirmation under the two
remaining protocols before being considered final.

## How it went

- Four sessions of the rotation calibration (`vega_compute.threads`, 27
  reps, 1,048,576 and 8,388,608 elements, steps 6 and 16, counts 1–16,
  ascending/descending order), on AC power with LHM sensors active (elevated
  helper, UAC approved; mean Tctl 82 °C, package 13.6 W, battery 100%
  charging, `reader_errors` zero).
- **Outcome: the 1D policy holds.** With the libgomp default, 6 threads is
  best in both sessions at 8.39M for both step counts, as with active wait.
  Under passive wait the 1D gradient flattens (t4/t6/t8 within 1% at 6
  steps; best thread count inconsistent across sessions): there is no
  universal "passive" 1D policy, but production uses the default.
- 1M: the low zone is confirmed under all protocols (best at 1–4 threads at
  6 steps; at 16 steps t4–t6, with t8 in default A within 1% — noise).

## Decisions and adjustments

- The first draft of the table in the plan claimed "the best drops to t1–t2
  in session B" for 1M: not correct for the 16 steps (B t6/t4, and t8 in
  default A within 0.6%). The sentence was fixed before closing; the numbers
  were in the sample, the sentence was not.
- Level differences between protocols (passive ~8% slower than active,
  default in between) must not be compared across sessions: discipline
  already recorded ("the two methodologies answer different questions").
- The Optuna blocks search (7–10 thread regime) was NOT repeated: declared —
  the agreed item covered the sweep; the blocks regime remains a measurement
  of a different regime, per the seventh increment.

## Checks

No code changes in this increment (measurements and documents only). Closing
checks: `ruff format --check` and `ruff check` clean (44 files), Pyright 0
errors, no tests touched (113 still green from the last run).

## Next steps

1. The 2D/1D asymmetry against the default (slope→16 threads, SAXPY→6)
   remains a hypothesis to isolate (1D bandwidth wall) — only if an explicit
   passive policy is ever needed.
2. Still open from PLAN: DirectML OCR profiling on real pages; cold selector
   measurements and shape-switch costs.
