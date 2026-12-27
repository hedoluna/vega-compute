# Session log — thirteenth increment (2026-12-28)

Public 1D chain API and PyPI metadata. Operator request: "procedi con 1 e 2,
commit e push" (fused_chain + PyPI readiness, from the post-launch gap
analysis).

## What we wanted to do

Close the two gaps that still conditioned the Show HN launch: the flagship 1D
finding had no consumer API (only the slope kernel was exposed), and the
package metadata was too thin for a clean `pip install`.

## Successes

- **`vega_compute.fused_chain`** with the same contract as `fused_slope`:
  automatic path = calibrated `chain_1d` policy above ~1M elements, compiled
  serial kernel below it, explicit counts strict, pool restored in `finally`.
  Bitwise NumPy parity verified on the serial path; explicit-parallel
  matches serial.
- **PyPI metadata**: description, readme, keywords, classifiers, URLs;
  `pip wheel` produces `vega_compute-0.1.0-py3-none-any.whl` with complete
  METADATA (inspected the wheel, not just the build log). `dist/` already
  gitignored. Publishing stays an owner decision; nothing technical remains.
- README documents `fused_chain` next to `fused_slope`.

## Failures and fixes

- First `sweep`-style test failed because the spy recorded the pool **restore**
  too (`[2, 16]`): the code was right, the expectation was wrong — the set and
  the restore are both legitimate; fixed the assertion to `[policy, before]`.
- `pip wheel --no-build-isolation` failed (setuptools absent from the venv):
  rebuilt with default isolation, which is the correct path anyway.

## External reviews

Codex and agy were run on the diff before commit, as the operator now requires
for every increment. Findings and dispositions are recorded in the commit
body; any accepted fix is included in this increment's green battery.

## Verification

| Check | Result |
|---|---|
| `pytest -q` | 144 passed (8 new) |
| `ruff check` / `format --check` | clean |
| `pyright --pythonpath` | 0 errors |
| `pip wheel` | clean, METADATA inspected |

## Next steps

1. Show HN launch — everything is in place (CI green, license, calibrate,
   crossover, both kernels as policy-aware APIs).
2. Post-launch: generalized 2D stencil + GPU stencil crossover, PyPI publish
   (owner decision), fused DEM family, POSIX monitor fallback.
