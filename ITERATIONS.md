# Iteration Log

<!--
Per-iteration template (copy when adding a new iter entry under "## Iterations"):

### Iter N — Short title

- **Hypothesis:** Why this change is expected to help
- **Changes:** What was modified (candidate file)
- **Bench** (`scripts/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/<file>.mlir
  - Exit code / `CORRECT` / ten-case MutaKernel: ___
  - kernel_ticks per case (id: ticks): ___
  - Total ticks: ___ (vs base ___: ___%)
  - Per-case regressions vs base: none / list
- **Analysis:** Why it worked or failed
- **Next:** What to try next

Append one row per iter to the Summary table below.
Status values: improved / no-change / regression / failed.

Evaluation contract (fixed by the user; do not add or remove flags):
  /mnt/d/01work/agent/wsl-env/.venv/bin/python scripts/validate-pre-split.py --candidate solution/<file>.mlir
A candidate ranks only if exit code is 0, all ten MutaKernel checks pass and the
run prints `CORRECT=True`. Timing region: gem5 Atomic SE, from the
`_mlir_ciface_pre_split_mixes` wrapper entry to the first instruction back in
`main` (scripts/compare-ame-tiles.py `measure()`).
Case order: legacy-tail(3) single-token(1) single-block(2) multi-block(8)
large-values-tail(9) large-values-full(16) four-tokens-zero-pre-scale(4)
five-tokens-zero-post-scale(5) six-tokens-zero-comb-scale(6)
seven-tokens-mixed-scales(7). Numbers in parentheses are token counts.
-->

## Summary

| Iter | Title | Total ticks | vs base | Status |
|------|-------|-------------|---------|--------|
| baseline | Unmodified copy of the original | 222,512,000 | 0.00% | baseline |

## Iterations

### Baseline — Unmodified copy of the original kernel

- **Hypothesis:** None (reproduction run). The unmodified copy has to reproduce the last recorded total of 222,512,000 ticks before any comparison starts.
- **Changes:** `kernels/pre_split_mixes/pre_split_mixes.mlir` copied byte-for-byte to `solution/pre_split_mixes.base.mlir` (sha256 `308e3185…` for both). The original file is untouched.
- **Bench** (`scripts/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes.base.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass (both the baseline lane and the candidate lane report `pass` in every case)
  - kernel_ticks per case: legacy-tail: 13071000; single-token: 5674000; single-block: 7054000; multi-block: 29858000; large-values-tail: 32273000; large-values-full: 54756000; four-tokens-zero-pre-scale: 15052000; five-tokens-zero-post-scale: 18649000; six-tokens-zero-comb-scale: 20662000; seven-tokens-mixed-scales: 25463000
  - Total ticks: 222,512,000 (reference 222,512,000: identical; every case also equals the harness's own baseline lane)
  - Per-case regressions vs base: none
- **Analysis:** The rerun matches the recorded total exactly and is identical case by case, so the evaluation is deterministic and there is no per-group difference to explain.
- **Next:** The four-way comparison: iter-1 = 2-token blocking + tile reuse, iter-2 = 4-token blocking with the original tile access strategy, iter-3 = 4-token blocking + tile reuse.
