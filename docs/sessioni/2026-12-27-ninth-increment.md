# Session log — ninth increment (2026-12-27)

Integration of the fused chain into a single caller of the external
application with explicit opt-in and a way to turn it off, per the eighth
increment's decision. Operator request: "proceed with the integration of the
fused chain in one caller with explicit opt-in and 16-thread default".

## What we meant to do

Bring the fused chain validated on real DEMs (eighth increment, 16-thread
candidate) into the real caller, behind an explicit option that can be turned
off, without changing the project's default behavior.

## Decisions

- **The caller is `generate_probability_map`** (src/analysis.py): it is the
  path measured by the eighth increment and has exactly two slope lines in a
  single function. The other five `calculate_slope` sites stay NumPy — "one
  single caller", per the work cycle.
- **Policy in code, choice outside**: `resolve_threads` (16 default, strict
  validation against the limit) separated from `fused_slope` (compute + mask
  restoration in `finally`), per the repository's SOLID rule.
- **Runtime flag, not a module constant**: `config.fused_slope_enabled()`
  reads the application-specific `APP_FUSED_SLOPE` variable on every call, on
  the pattern of `is_offline()`, so the child workers inherit the CLI choice;
  `main()` of the CLI restores the environment as it does for the network
  keys.
- **Explicit fallback**: without vega_compute/numba the gate warns and uses
  NumPy, on the project's optional-accelerator convention (requirements.txt,
  comment added).
- **Opt-in with off by default**: verified end-to-end that a single CLI run
  pays ≈1.2 s of Numba startup (import + layer) against ≈13 ms saved on the
  pipeline's single slope call: the default is off and the plan records when
  the flag pays off.

## Successes

- The external application's suite: **768 passed** (3 new); the vega suite:
  **113 passed** (6 new). Ruff/format/Pyright clean on vega; the external
  application's new/modified files pass their own checks.
- End-to-end parity in the real function on a real window (1212×1060):
  max|Δprob| = 1.6e-07 between flag off and on, no fallback warning.
- Reversible, honest install: `pip install --user -e "C:/dev/vega-compute[jit]"`
  into the Windows py3.12; warm call 2.9 ms (JIT cache on disk) against
  ≈16 ms NumPy at the same window.

## Failures and fixes

- The integration had broken `analysis.py`'s import order (I001) and
  introduced a style error in config.py: fixed with `ruff check --fix` on
  the touched files only. Two errors in tests/test_analysis.py (F401 unused
  `pytest`, B905 `zip` without `strict`) predate HEAD and remain: not from
  this session.
- The first reading of the end-to-end timings was wrong: we attributed the
  +0.6 s to the call; the separate measurement shows it is the one-time
  per-process cost (Numba import + layer init ≈1.2 s, warm call 2.9 ms).
  Recorded in the plan; it is the reason for the off default.
- Local LSP diagnostics again flagged numba as unresolved in vega: false
  alarm without the venv; the Pyright CLI with `--pythonpath` gives 0
  errors.

## Operational notes

- The external application's WSL venv (described in `.wolf/STATUS.md`) does
  not receive the install: there `--fused-slope` stays inert with a warning
  and NumPy. The external application's STATUS was updated with a compact
  section, per its own convention.
- No commit in either repository, per the rule.

## Checks

| Check | Result |
|---|---|
| `pytest -q` (vega) | 113 passed |
| `ruff check` / `format --check` (vega) | clean, 43 files |
| `pyright --pythonpath` (vega) | 0 errors |
| `pytest -q` (external application) | 768 passed |
| `ruff check` (external application, touched files) | clean (2 pre-existing in test_analysis.py) |
| End-to-end prob map parity | max Δ 1.6e-07 |

## Next steps

1. If the opt-in becomes the default in some batch path, re-evaluate the
   startup cost (numba preload or a dedicated process, as the per-child
   benchmark already does).
2. The 1D 6-thread policy is still open: if needed, repeat the 1D sweep
   under passive/default wait (see the eighth increment).
3. Still open from PLAN: DirectML OCR profiling on real pages; cold selector
   measurements and shape-switch costs.
