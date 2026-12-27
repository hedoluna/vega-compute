# Session log — eleventh increment (2026-12-27)

Stage-by-stage OCR profiling on real pages, CPU vs DirectML. Operator
request: "proceed with the DirectML OCR profiling on real pages" (open item
from the initial work plan).

## What we meant to do

Identify the dominant phase of OCR on real data (rendering, preprocessing,
detection, orientation, recognition, postprocessing), comparing CPU and
DirectML in the same environment, with fixed model, DPI, and page order,
separating real inferences from cache reads.

## Successes

- **Generic stage profiler** in the external OCR application
  (`tools/profile_stages.py`): it wraps the three RapidOCR modules with
  stopwatch proxies instead of replicating the flow — rapidocr 1.4.4's
  `elapse` returns `None` in the external OCR application's engine path, so
  internal measurement was the only faithful route. The `__call__` flow
  stays the production one; decode and total measured around it; provider
  verified from the real ONNX sessions (`stato_motore`), not inferred.
- **Dominant phase identified: recognition** (56–75% of the total on CPU,
  56–71% on DirectML), with detection second (25–42% / ~15–22%); cls,
  decoding, and other ≤ 5% combined. PDF rendering is not in play: the
  pages are images; the pipeline's preprocessing (deskew) is not in the
  direct-engine path — declared.
- **Text parity**: the SHA256 of the assembled text identical between CPU
  and DirectML on all five pages (same lines, median confidence).
- Ruff, format, and Pyright clean on the new tool (the external OCR
  application's scope; its pyright includes `tools`).

## Failures and fixes

- First draft of the tool had a Cyrillic character in an identifier
  (`profilа_pagina`): LSP diagnostics caught it immediately, fixed before
  execution. In two edit calls the edit tool rejected scripts with empty
  `@@:find` blocks or with `@@:before` mixed with `@@:rep`: fixed by
  re-reading the file state.
- The project called `RapidOcrEngine().recognize` for warmup: redundant (it
  built a useless wrapper); simplified to calling the underlying engine
  directly, same instance as the stopwatches.

## Notes and decisions

- The two runs (forced CPU, automatic DirectML) are separate processes: the
  per-process engine singleton avoids mixed sessions.
- Five pages of the same size (2384×1686) and 3 reps: the rec/det ratio on
  very different pages may change; declared in the plan.
- Full outputs outside the repositories (the user benchmark folder, SHA256
  hashes recorded in the plan); no page content here.
- Consistent with the application's December 16 DirectML session
  (end-to-end totals): at equal library the real gain is 1.27–1.51×, and
  the remaining lever is recognition (rec batching, ONNX operators), as
  already planned.

## Next steps

1. Closed item: dominant phase identified (recognition). The recorded
   levers remain in the external OCR application (rec batching, ONNX
   operators).
2. Full translation of the repository into English for publication, with
   removal of the references to the other projects (except fft).
