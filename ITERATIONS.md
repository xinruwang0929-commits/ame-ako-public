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
| 1 | Variant 2: 2-token blocking + tile reuse | 201,794,000 | -9.31% | improved (2 single-block cases regress) |
| 2 | Variant 3: 4-token blocking, original tile access | 181,390,000 | -18.48% | improved (no per-case regression) |
| 3 | Variant 4: 4-token blocking + tile reuse | 174,566,000 | -21.55% | improved (2 single-block cases regress); fastest of the four |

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

### Iter 1 — Variant 2: 2-token blocking + tile reuse

- **Hypothesis:** The scale-broadcast tile and the bias tile depend only on the column group, not on the token block, yet the original re-packs and reloads them for every block. Preparing them once per group (group loop outside, block loop inside) and reusing them across blocks removes that work. It also shortens the per-block AME section, because `%cfg` then seeds three ops instead of five and the backend inserts two tile copies instead of four. Block size stays at 2 tokens.
- **Changes:** `solution/pre_split_mixes.2tok_reuse.mlir`, built independently from the original. Group loop moved outside the block loop; scale and bias tiles packed and loaded once per group, each with a single-use type seed; the block loop packs only the input tile; the block's AME ops keep the original `%cfg` seeding; epilogue unchanged. Inactive rows now produce `z = bias` instead of `0`; the epilogue reads only valid rows, so outputs are unaffected.
- **Bench** (`scripts/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes.2tok_reuse.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 11429000; single-token: 5847000; single-block: 8029000; multi-block: 24429000; large-values-tail: 29311000; large-values-full: 48661000; four-tokens-zero-pre-scale: 13253000; five-tokens-zero-post-scale: 17707000; six-tokens-zero-comb-scale: 19617000; seven-tokens-mixed-scales: 23511000
  - Total ticks: 201,794,000 (vs base 222,512,000: -9.31%)
  - Per-case regressions vs base: single-token (1 token) +173,000 (+3.05%); single-block (2 tokens) +975,000 (+13.82%)
- **Analysis:** Eight cases improve (from -5.05% on five-tokens to -18.18% on multi-block). The two cases with a single block per group regress: the packing is split into a per-group scale/bias loop and a per-block input loop, which adds one loop's overhead per group, and with one block there is nothing to amortize it against. A compile-only look at the disassembly explains the mechanism of the reuse itself: the backend spills the two reused tiles to the stack at group level and reloads each of them every block (7 instructions per tile), because the block loop contains `expf` calls, so tiles never stay in matrix registers across the call. The per-block AME section drops from 63 to about 36 instructions.
- **Next:** iter-2 = variant 3, 4-token blocking with the original tile access strategy.

### Iter 2 — Variant 3: 4-token blocking, original tile access strategy

- **Hypothesis:** A 4x4 tile holds 4 tokens, but the original fills at most 2 rows with real data and still packs all 16 elements of three tiles and pays the full AME section for every block. Processing 4 tokens per block halves the number of blocks for every full block, so the per-block work (packing, tile copies, tile loads) serves twice as many tokens. The per-token work (`expf`, output stores) is unchanged.
- **Changes:** `solution/pre_split_mixes.4tok.mlir`, built independently from the original. Only two things differ: the block loop step (2 to 4) and the cap on valid rows (2 to 4). The disassembly differs from the original in exactly 7 constant operands. Tail blocks (1, 2 or 3 tokens left) keep the original zero-fill for inactive rows and the epilogue still iterates over valid rows only.
- **Bench** (`scripts/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes.4tok.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 9606000; single-token: 5674000; single-block: 7053000; multi-block: 22928000; large-values-tail: 26821000; large-values-full: 43852000; four-tokens-zero-pre-scale: 11587000; five-tokens-zero-post-scale: 15923000; six-tokens-zero-comb-scale: 17935000; seven-tokens-mixed-scales: 20011000
  - Total ticks: 181,390,000 (vs base 222,512,000: -18.48%)
  - Per-case regressions vs base: none (single-token 0, single-block -1,000 which is one cycle of code-layout difference)
- **Analysis:** Every case with at least 3 tokens improves by 13% to 27%. Cases with a single block (1 and 2 tokens) are unchanged, as expected: a 4-token block does the same work as the original 2-token block when no second block exists. The improvement tracks the reduction in the number of blocks: 16 tokens go from 8 blocks to 4 (-19.9%), 3 tokens from 2 blocks to 1 (-26.5%). Tail correctness for 1, 2 and 3 remaining tokens is covered by single-token (1), single-block (2), legacy-tail (one block of 3), five-tokens (4+1), six-tokens (4+2), seven-tokens (4+3) and large-values-tail (4+4+1); all pass.
- **Next:** iter-3 = variant 4, 4-token blocking + tile reuse.

### Iter 3 — Variant 4: 4-token blocking + tile reuse

- **Hypothesis:** Both factors at once. With 4 tokens per block the reused scale and bias tiles serve twice as many tokens before the next reload, so the reuse should still help on top of the blocking, but by less than it did at 2 tokens.
- **Changes:** `solution/pre_split_mixes.4tok_reuse.mlir`. Identical to the iter-1 candidate except for the same two constants as iter-2 (block step 2 to 4, valid-row cap 2 to 4); the disassembly differs from iter-1's in exactly those 7 constant operands.
- **Bench** (`scripts/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes.4tok_reuse.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 9455000; single-token: 5847000; single-block: 8023000; multi-block: 20481000; large-values-tail: 25447000; large-values-full: 40933000; four-tokens-zero-pre-scale: 11279000; five-tokens-zero-post-scale: 15775000; six-tokens-zero-comb-scale: 17679000; seven-tokens-mixed-scales: 19647000
  - Total ticks: 174,566,000 (vs base 222,512,000: -21.55%)
  - Per-case regressions vs base: single-token (1 token) +173,000 (+3.05%); single-block (2 tokens) +969,000 (+13.74%)
- **Analysis:** Fastest of the four variants. The two factors are sub-additive: blocking alone gives -18.48%, reuse alone -9.31%, together -21.55% instead of -27.79%. On top of 4-token blocking, reuse is worth another 3.76% (181,390,000 to 174,566,000); on top of reuse, blocking is worth 13.49% (201,794,000 to 174,566,000). The single-block cases regress for the same reason as in iter-1 (one extra packing loop per group, nothing to amortize), so here blocking is the larger and safer factor and reuse is the smaller one that costs on very short inputs.
- **Next:** Two local changes on top of this candidate (the fastest passing one), each run on all ten cases.
