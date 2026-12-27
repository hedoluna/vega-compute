# Session log — twelfth increment (2026-12-28)

Machine policy, GPU crossover and continuous integration, with external CLI
reviews before the commit. Operator request: "implementa A, B e C, poi commit
e push", plus the mid-work addition "usa anche codex cli per avere delle
review e magari anche agy cli".

## What we wanted to do

Close the three gaps identified before the Show HN launch: (A) a one-command
calibration that writes a machine policy the kernels actually consume, (B) the
GPU-resident crossover measurement that completes the "when does the GPU help"
story, (C) a CI workflow.

## Successes

- **A**: `vega_compute.policy` + `vega_compute.calibrate`, test-first. The
  smoke run reproduced in ~12 s the two policies that took four increments to
  establish (chain_1d → 6, stencil_2d → 16) — the strongest possible
  demonstration that the calibration is the product.
- **B**: `vega_compute.crossover` adds the honest CPU reference (compiled
  parallel chain at the calibrated policy) to the existing GPU paths and
  extracts the first winning step count. Hardware sweep on the Vega iGPU: the
  fused CPU chain is flat in steps (5.4–5.8 ms at 8M for 1–16 dependent
  updates); the resident iGPU never catches it in range and only beats NumPy
  from 8–16 steps at ≥ 4M.
- **C**: CI on ubuntu/windows × Python 3.11/3.13, GPU tests excluded by
  marker, ruff + pyright in the workflow.
- Both external reviews returned concrete, actionable findings; all accepted
  ones were fixed and the battery re-run green (136 tests).

## Failures and fixes

- First version of `calibrate.sweep_2d` returned a precomputed array as the
  "numpy" runner — the median would have been dishonestly tiny. Caught before
  running: rewritten so the NumPy chain computes fresh on every call, with
  `np.gradient` (the parity semantics).
- Codex found [P2]: the crossover CPU runner could request more threads than
  the local Numba limit allows (policy file from a bigger machine) → clamped.
- agy found [High]: the CI pyright step would have failed without
  optuna/wgpu installed (it reproduced 33 false unresolved imports with the
  wrong interpreter); [Medium]: policy file I/O inside the timed region;
  [Low]: `AttributeError` on non-dict JSON roots instead of `TypeError`.
  All fixed; `TypeError` chosen per ruff TRY004.
- The edit tool rejected one batched edit and one PLAN link was written as
  "tredicesimo" for a twelfth increment — both caught and corrected.

## Notes and decisions

- agy could not receive the diff inline (Windows command-line length limit):
  it explored the repository itself with file access — the better pattern for
  agent CLIs on Windows.
- codex could not run the test suite in its sandbox (no usable temp
  directory): its finding was static-analysis only, and it was correct.
- The crossover JSON is a cataloged raw sample; the policy file stays
  user-local and is not committed.

## Verification

| Check | Result |
|---|---|
| `pytest -q` | 136 passed (23 new) |
| `pytest -q -m "not gpu"` (CI parity) | 117 passed, 19 deselected |
| `ruff check` / `format --check` | clean, 52 files |
| `pyright --pythonpath` | 0 errors |
| Calibration smoke | 6/16 threads reproduced in ~12 s |
| Crossover hardware sweep | see PLAN, twelfth increment |

## Next steps

1. Show HN launch (title + first comment already drafted in
   `C:/dev/hn-vega-show-draft.md` — outside the repositories).
2. Post-launch candidates from the earlier gap analysis: generalized 2D
   stencil (slope as a special case), PyPI publish (owner decision), fused
   DEM family (curvature, roughness), POSIX monitor fallback.
