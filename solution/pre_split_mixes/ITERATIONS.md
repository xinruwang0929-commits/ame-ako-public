# Iteration Log

<!--
Per-iteration template (copy when adding a new iter entry under "## Iterations"):

### Iter N — Short title

- **Hypothesis:** Why this change is expected to help
- **Changes:** What was modified (candidate file)
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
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
  /mnt/d/01work/agent/wsl-env/.venv/bin/python scripts/pre_split_mixes/validate-pre-split.py --candidate solution/<file>.mlir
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
| 4 | Local change 1: variant 4 + AME sigmoid | 84,030,000 | -62.24% | improved (no per-case regression) |
| 5 | Local change 2: full blocks access the matrices directly with AME | 44,620,000 | -79.95% | improved vs base (single-block +9.99% vs iter 4) |
| final | `solution/pre_split_mixes/pre_split_mixes.mlir`, byte-identical copy of iter 5 | 44,620,000 | -79.95% | final; identical to iter 5 in every case |

## Iterations

### Baseline — Unmodified copy of the original kernel

- **Hypothesis:** None (reproduction run). The unmodified copy has to reproduce the last recorded total of 222,512,000 ticks before any comparison starts.
- **Changes:** `kernels/pre_split_mixes/pre_split_mixes.mlir` copied byte-for-byte to `solution/pre_split_mixes/pre_split_mixes.base.mlir` (sha256 `308e3185…` for both). The original file is untouched.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.base.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass (both the baseline lane and the candidate lane report `pass` in every case)
  - kernel_ticks per case: legacy-tail: 13071000; single-token: 5674000; single-block: 7054000; multi-block: 29858000; large-values-tail: 32273000; large-values-full: 54756000; four-tokens-zero-pre-scale: 15052000; five-tokens-zero-post-scale: 18649000; six-tokens-zero-comb-scale: 20662000; seven-tokens-mixed-scales: 25463000
  - Total ticks: 222,512,000 (reference 222,512,000: identical; every case also equals the harness's own baseline lane)
  - Per-case regressions vs base: none
- **Analysis:** The rerun matches the recorded total exactly and is identical case by case, so the evaluation is deterministic and there is no per-group difference to explain.
- **Next:** The four-way comparison: iter-1 = 2-token blocking + tile reuse, iter-2 = 4-token blocking with the original tile access strategy, iter-3 = 4-token blocking + tile reuse.

### Iter 1 — Variant 2: 2-token blocking + tile reuse

- **Hypothesis:** The scale-broadcast tile and the bias tile depend only on the column group, not on the token block, yet the original re-packs and reloads them for every block. Preparing them once per group (group loop outside, block loop inside) and reusing them across blocks removes that work. It also shortens the per-block AME section, because `%cfg` then seeds three ops instead of five and the backend inserts two tile copies instead of four. Block size stays at 2 tokens.
- **Changes:** `solution/pre_split_mixes/pre_split_mixes.2tok_reuse.mlir`, built independently from the original. Group loop moved outside the block loop; scale and bias tiles packed and loaded once per group, each with a single-use type seed; the block loop packs only the input tile; the block's AME ops keep the original `%cfg` seeding; epilogue unchanged. Inactive rows now produce `z = bias` instead of `0`; the epilogue reads only valid rows, so outputs are unaffected.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.2tok_reuse.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 11429000; single-token: 5847000; single-block: 8029000; multi-block: 24429000; large-values-tail: 29311000; large-values-full: 48661000; four-tokens-zero-pre-scale: 13253000; five-tokens-zero-post-scale: 17707000; six-tokens-zero-comb-scale: 19617000; seven-tokens-mixed-scales: 23511000
  - Total ticks: 201,794,000 (vs base 222,512,000: -9.31%)
  - Per-case regressions vs base: single-token (1 token) +173,000 (+3.05%); single-block (2 tokens) +975,000 (+13.82%)
- **Analysis:** Eight cases improve (from -5.05% on five-tokens to -18.18% on multi-block). The two cases with a single block per group regress: the packing is split into a per-group scale/bias loop and a per-block input loop, which adds one loop's overhead per group, and with one block there is nothing to amortize it against. A compile-only look at the disassembly explains the mechanism of the reuse itself: the backend spills the two reused tiles to the stack at group level and reloads each of them every block (7 instructions per tile), because the block loop contains `expf` calls, so tiles never stay in matrix registers across the call. The per-block AME section drops from 63 to about 36 instructions.
- **Next:** iter-2 = variant 3, 4-token blocking with the original tile access strategy.

### Iter 2 — Variant 3: 4-token blocking, original tile access strategy

- **Hypothesis:** A 4x4 tile holds 4 tokens, but the original fills at most 2 rows with real data and still packs all 16 elements of three tiles and pays the full AME section for every block. Processing 4 tokens per block halves the number of blocks for every full block, so the per-block work (packing, tile copies, tile loads) serves twice as many tokens. The per-token work (`expf`, output stores) is unchanged.
- **Changes:** `solution/pre_split_mixes/pre_split_mixes.4tok.mlir`, built independently from the original. Only two things differ: the block loop step (2 to 4) and the cap on valid rows (2 to 4). The disassembly differs from the original in exactly 7 constant operands. Tail blocks (1, 2 or 3 tokens left) keep the original zero-fill for inactive rows and the epilogue still iterates over valid rows only.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.4tok.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 9606000; single-token: 5674000; single-block: 7053000; multi-block: 22928000; large-values-tail: 26821000; large-values-full: 43852000; four-tokens-zero-pre-scale: 11587000; five-tokens-zero-post-scale: 15923000; six-tokens-zero-comb-scale: 17935000; seven-tokens-mixed-scales: 20011000
  - Total ticks: 181,390,000 (vs base 222,512,000: -18.48%)
  - Per-case regressions vs base: none (single-token 0, single-block -1,000 which is one cycle of code-layout difference)
- **Analysis:** Every case with at least 3 tokens improves by 13% to 27%. Cases with a single block (1 and 2 tokens) are unchanged, as expected: a 4-token block does the same work as the original 2-token block when no second block exists. The improvement tracks the reduction in the number of blocks: 16 tokens go from 8 blocks to 4 (-19.9%), 3 tokens from 2 blocks to 1 (-26.5%). Tail correctness for 1, 2 and 3 remaining tokens is covered by single-token (1), single-block (2), legacy-tail (one block of 3), five-tokens (4+1), six-tokens (4+2), seven-tokens (4+3) and large-values-tail (4+4+1); all pass.
- **Next:** iter-3 = variant 4, 4-token blocking + tile reuse.

### Iter 3 — Variant 4: 4-token blocking + tile reuse

- **Hypothesis:** Both factors at once. With 4 tokens per block the reused scale and bias tiles serve twice as many tokens before the next reload, so the reuse should still help on top of the blocking, but by less than it did at 2 tokens.
- **Changes:** `solution/pre_split_mixes/pre_split_mixes.4tok_reuse.mlir`. Identical to the iter-1 candidate except for the same two constants as iter-2 (block step 2 to 4, valid-row cap 2 to 4); the disassembly differs from iter-1's in exactly those 7 constant operands.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.4tok_reuse.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 9455000; single-token: 5847000; single-block: 8023000; multi-block: 20481000; large-values-tail: 25447000; large-values-full: 40933000; four-tokens-zero-pre-scale: 11279000; five-tokens-zero-post-scale: 15775000; six-tokens-zero-comb-scale: 17679000; seven-tokens-mixed-scales: 19647000
  - Total ticks: 174,566,000 (vs base 222,512,000: -21.55%)
  - Per-case regressions vs base: single-token (1 token) +173,000 (+3.05%); single-block (2 tokens) +969,000 (+13.74%)
- **Analysis:** Fastest of the four variants. The two factors are sub-additive: blocking alone gives -18.48%, reuse alone -9.31%, together -21.55% instead of -27.79%. On top of 4-token blocking, reuse is worth another 3.76% (181,390,000 to 174,566,000); on top of reuse, blocking is worth 13.49% (201,794,000 to 174,566,000). The single-block cases regress for the same reason as in iter-1 (one extra packing loop per group, nothing to amortize), so here blocking is the larger and safer factor and reuse is the smaller one that costs on very short inputs.
- **Next:** Two local changes on top of this candidate (the fastest passing one), each run on all ten cases.

### Iter 4 — Local change 1: sigmoid computed on the tile with AME elementwise ops

- **Hypothesis:** After iter 3, `expf` is the largest region: 43.4% of ticks on the seven-token case (56 calls, about 152 cycles each including the two-cycle fetch penalty), and the scalar sigmoid epilogue is another part of the 22.9% epilogue region. The scale of the improvement is the same for every token count, so the two single-block cases that regressed in iter 1 and iter 3 should recover here.
- **Changes:** `solution/pre_split_mixes/pre_split_mixes.4tok_reuse_amesig.mlir`, iter 3's candidate plus one local change in the sigmoid path. Groups 0 and 1 no longer call `expf` per element. The sigmoid is computed on the whole tile: `t = mmul.ew(z, -log2 e)`, `e = mexp2.ew(t)`, `d = madd.ew(e, 1)`, `s = mrec.ew(d)`, then `mss.rm` and a scalar copy of the valid rows; pre's `+ epsilon` and post's `x 2` are applied in that scalar copy. Two constant tiles (`-log2 e`, `1.0`) are packed and loaded once per call. Every sigmoid step uses the previous result as its type seed and that result has no later use, so the backend updates one matrix register in place. Blocking, tile reuse and the comb path are unchanged from iter 3.
- **Numerics (checked before spending the attempt):** this is the only candidate whose outputs are not bit-identical to the original. The simulator evaluates `mexp2.ew` as `std::exp2` and `mrec.ew` as `1.0L / av` in `long double`, then rounds to FP32 (ztt_arith.isa:1758-1764). An offline emulation of the whole path over the ten cases' inputs, compared with the validator's torch reference, gave a maximum `|error| / tolerance` of 0.0132 (largest absolute error 2.38e-7), against the unchanged tolerance `rtol=1e-5, atol=1e-6`.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.4tok_reuse_amesig.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 5683000; single-token: 4579000; single-block: 4583000; multi-block: 10241000; large-values-tail: 11441000; large-values-full: 16521000; four-tokens-zero-pre-scale: 6241000; five-tokens-zero-post-scale: 7777000; six-tokens-zero-comb-scale: 8247000; seven-tokens-mixed-scales: 8717000
  - Total ticks: 84,030,000 (vs base 222,512,000: -62.24%; vs iter 3: -51.85%)
  - Per-case regressions vs base: none (every case improves, from -19.30% on single-token to -69.83% on large-values-full)
- **Analysis:** All ten cases pass under the unchanged correctness check. A side effect accounts for part of the gain: with no call left in the kernel, the backend keeps the reused tiles and the constant tiles in matrix registers for the whole call instead of spilling them to the stack and reloading per block, so the per-block AME section drops from about 36 to about 24 instructions. The single-block cases now beat the original (-19.30% and -35.03%), which removes the regression that tile reuse introduced in iter 1 and iter 3.
- **Next:** Local change 2 on top of this candidate: for full blocks, read the input tile with `mls.st` and write the comb tile with `mss.st` directly in the original matrices, keeping the scalar path for tail blocks.

### Iter 5 — Local change 2: full blocks read and write the original matrices directly with AME memory ops

- **Hypothesis:** After iter 4 the AME section is only 5% of ticks. 89% is scalar staging: input-tile packing 42.4%, the scalar copy of results 29.2%, scale/bias packing 17.4% (seven-token case). For a full block the tiles line up with the matrices: 4 input rows of 4 floats at a 96-byte stride, comb rows at 64 bytes, and pre/post rows as 16 contiguous floats. AME memory ops can move all of them directly, with no scalar staging.
- **Changes:** `solution/pre_split_mixes/pre_split_mixes.4tok_reuse_amesig_direct.mlir`, iter 4's candidate plus one local change in the block body, which now branches on `valid == 4`. Full blocks: `mls.st` loads the input tile from x (stride 96), `mmul.ew` and `madd.ew` update it in place; comb groups store with `mss.st` (stride 64); sigmoid groups compute the sigmoid on the tile, add epsilon (`madd.ew` with an epsilon tile) or double it (`madd.ew` s + s), and store with `mss.rm` straight into pre/post. Addresses come from `memref.extract_aligned_pointer_as_index` on the input and output memrefs (the driver passes offset 0). Tail blocks (1, 2 or 3 tokens left) keep the iter-4 scalar path, so nothing outside the valid rows is read or written. Everything else is unchanged from iter 4.
- **Constraints checked before the attempt (compile-only):** Type: every tile carries the FP32 RNE descriptor and each op takes the previous result as its seed. Layout: `mls.st`/`mss.st` move `len` = 4 segments of 64 bytes at `base + segment x stride` (ztt_mem.isa:296-470), so tile row r, column c is x[start+r][base+c]; base addresses only need 4-byte alignment. Lifetime: no tile crosses an `scf.if`, and with no call in the kernel the reused and constant tiles stay in matrix registers. The disassembly shows the full-block path as `msettyp`, `mls.st (a5),t5` with t5 = 96, `mmul.ew`, `madd.ew`, then either `mss.st (a3),a5` with a5 = 64 or the four sigmoid ops and `mss.rm`.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.4tok_reuse_amesig_direct.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 5351000; single-token: 4499000; single-block: 5041000; multi-block: 3079000; large-values-tail: 4963000; large-values-full: 3107000; four-tokens-zero-pre-scale: 2662000; five-tokens-zero-post-scale: 4698000; six-tokens-zero-comb-scale: 5306000; seven-tokens-mixed-scales: 5914000
  - Total ticks: 44,620,000 (vs base 222,512,000: -79.95%; vs iter 4: -46.90%)
  - Per-case regressions vs base: none (from -20.71% on single-token to -94.33% on large-values-full)
  - Per-case regressions vs iter 4 (previous candidate): single-block (2 tokens) +458,000 (+9.99%). The other nine cases improve against iter 4 as well.
- **Analysis:** This is the lowest total of all tested candidates. The eight cases that contain at least one full block improve by 32% to 81% against iter 4, led by large-values-full (8 blocks to 4, all full). The three cases without a full block (legacy-tail, single-token, single-block) never execute the new path. The single-block case is slower than iter 4 although the tail path does the same work; the cause is examined in the notes below the iteration list.
- **Next:** Save this candidate verbatim as `solution/pre_split_mixes/pre_split_mixes.mlir` and run the full evaluation on that file.

### Final — `solution/pre_split_mixes/pre_split_mixes.mlir`

- **Hypothesis:** None (confirmation run). The lowest-total candidate that passes all ten cases is iter 5; the final file has to reproduce its numbers.
- **Changes:** `solution/pre_split_mixes/pre_split_mixes.4tok_reuse_amesig_direct.mlir` copied byte-for-byte to `solution/pre_split_mixes/pre_split_mixes.mlir` (sha256 `80007173…` for both). No manual reconstruction.
- **Bench** (`scripts/pre_split_mixes/validate-pre-split.py`, ten fixed cases from `scripts/pre_split_mixes/cases.json`):
  - Candidate: solution/pre_split_mixes/pre_split_mixes.mlir
  - Exit code 0 / `CORRECT=True` / ten-case MutaKernel: 10 of 10 pass
  - kernel_ticks per case: legacy-tail: 5351000; single-token: 4499000; single-block: 5041000; multi-block: 3079000; large-values-tail: 4963000; large-values-full: 3107000; four-tokens-zero-pre-scale: 2662000; five-tokens-zero-post-scale: 4698000; six-tokens-zero-comb-scale: 5306000; seven-tokens-mixed-scales: 5914000
  - Total ticks: 44,620,000 (vs base 222,512,000: -79.95%; the original takes 4.99x as many ticks)
  - Per-case regressions vs base: none
- **Analysis:** Identical to iter 5 in every case, so the evaluation is repeatable and the final file is the tested code. Measured deviation of the real simulator outputs from the reference (seven-token case): pre 2.98e-8, post 2.38e-7 (1.3% of the tolerance), comb bit-identical.

## Notes

### Why single-block is slower than in iter 4

A traced single-case run of both already-tested candidates (2 tokens, profile 1, same pipeline script and environment as the validator; no new candidate, `suite.json` untouched) reproduces the suite numbers exactly: iter 4 at 4,583,000 ticks, iter 5 at 5,041,000.

| Candidate | Traced instructions | Extra cycles from two-cycle fetches | Ticks |
|-----------|--------------------:|------------------------------------:|------:|
| iter 4 | 3,736 | 846,000 | 4,583,000 |
| iter 5 | 3,822 (+86) | 1,218,000 (+372,000) | 5,041,000 (+458,000) |

Only 86,000 of the 458,000 come from extra instructions (the per-block `valid == 4` test and the address computations, which run even when the tail path is taken). The other 372,000 come from instruction placement. In this gem5 atomic configuration a four-byte instruction that straddles a four-byte boundary costs two cycles, and the tail path's instruction sequence moved relative to those boundaries when the function grew: four-byte instructions at address 2 (mod 4) went from 837 executed (322 penalized) to 1,209 executed (646 penalized). The single-block case contains no full block, so the new path never runs; the slowdown is a code-layout effect, not extra work. The same layout effect explains the one-cycle differences elsewhere (for example single-block at -1,000 in iter 2), so differences of a few thousand ticks between candidates should not be over-read.

## Result

### Ranking (all listed runs: exit 0, `CORRECT=True`, 10 of 10 cases pass)

| Rank | Candidate | File in `solution/` | Total ticks | vs original |
|------|-----------|---------------------|------------:|------------:|
| 1 | iter 5 = final | `pre_split_mixes.mlir` (= `pre_split_mixes.4tok_reuse_amesig_direct.mlir`) | 44,620,000 | -79.95% |
| 2 | iter 4, local change 1 | `pre_split_mixes.4tok_reuse_amesig.mlir` | 84,030,000 | -62.24% |
| 3 | Variant 4, 4-token + tile reuse | `pre_split_mixes.4tok_reuse.mlir` | 174,566,000 | -21.55% |
| 4 | Variant 3, 4-token | `pre_split_mixes.4tok.mlir` | 181,390,000 | -18.48% |
| 5 | Variant 2, 2-token + tile reuse | `pre_split_mixes.2tok_reuse.mlir` | 201,794,000 | -9.31% |
| 6 | Original, 2-token | `pre_split_mixes.base.mlir` | 222,512,000 | 0 |

No candidate failed to compile, simulate or validate. The rerun of the unmodified copy reproduced the recorded 222,512,000 exactly.

### Per-case kernel_ticks (thousands; percent vs the original)

| Case (tokens) | Original | V2 reuse | V3 4-tok | V4 both | L1 sigmoid | L2 direct |
|---------------|---------:|---------:|---------:|--------:|-----------:|----------:|
| legacy-tail (3) | 13,071 | 11,429 (-12.56%) | 9,606 (-26.51%) | 9,455 (-27.66%) | 5,683 (-56.52%) | 5,351 (-59.06%) |
| single-token (1) | 5,674 | 5,847 (**+3.05%**) | 5,674 (0.00%) | 5,847 (**+3.05%**) | 4,579 (-19.30%) | 4,499 (-20.71%) |
| single-block (2) | 7,054 | 8,029 (**+13.82%**) | 7,053 (-0.01%) | 8,023 (**+13.74%**) | 4,583 (-35.03%) | 5,041 (-28.54%) |
| multi-block (8) | 29,858 | 24,429 (-18.18%) | 22,928 (-23.21%) | 20,481 (-31.41%) | 10,241 (-65.70%) | 3,079 (-89.69%) |
| large-values-tail (9) | 32,273 | 29,311 (-9.18%) | 26,821 (-16.89%) | 25,447 (-21.15%) | 11,441 (-64.55%) | 4,963 (-84.62%) |
| large-values-full (16) | 54,756 | 48,661 (-11.13%) | 43,852 (-19.91%) | 40,933 (-25.24%) | 16,521 (-69.83%) | 3,107 (-94.33%) |
| four-tokens (4) | 15,052 | 13,253 (-11.95%) | 11,587 (-23.02%) | 11,279 (-25.07%) | 6,241 (-58.54%) | 2,662 (-82.31%) |
| five-tokens (5) | 18,649 | 17,707 (-5.05%) | 15,923 (-14.62%) | 15,775 (-15.41%) | 7,777 (-58.30%) | 4,698 (-74.81%) |
| six-tokens (6) | 20,662 | 19,617 (-5.06%) | 17,935 (-13.20%) | 17,679 (-14.44%) | 8,247 (-60.09%) | 5,306 (-74.32%) |
| seven-tokens (7) | 25,463 | 23,511 (-7.67%) | 20,011 (-21.41%) | 19,647 (-22.84%) | 8,717 (-65.77%) | 5,914 (-76.77%) |
| **Total** | **222,512** | **201,794 (-9.31%)** | **181,390 (-18.48%)** | **174,566 (-21.55%)** | **84,030 (-62.24%)** | **44,620 (-79.95%)** |

Regressions against the original are in bold: the two single-block cases in both tile-reuse variants of the four-way comparison. None in iter 4, iter 5 or the final run.

### What the four-way comparison says

- Blocking from 2 to 4 tokens per block: -18.48% without tile reuse, -13.49% with it. It never costs anything; the two cases with a single block are unchanged.
- Tile reuse: -9.31% at 2 tokens, -3.76% at 4 tokens. It costs 3.05% and about 13.8% on the two single-block cases, because the packing is split into a per-group loop and a per-block loop and one block cannot amortize the extra loop.
- The two factors are sub-additive: -21.55% together against -27.79% if they added.

### Changes retained in the final file

1. 4-token blocking (variant 3). Tail blocks of 1, 2 or 3 tokens keep the zero-fill path.
2. Tile reuse (variant 2): the scale-broadcast and bias tiles are packed and loaded once per column group and reused by every token block.
3. Sigmoid computed on the tile with `mmul.ew`, `mexp2.ew`, `madd.ew`, `mrec.ew` instead of one `expf` call per element (iter 4).
4. Full blocks read the input tile with `mls.st` and write comb with `mss.st` and pre/post with `mss.rm` directly in the matrices; tail blocks keep the scalar path (iter 5).

### Caveats

- From iter 4 on, the sigmoid outputs are not bit-identical to the original: the sigmoid is evaluated as 1 / (1 + 2^(-z log2 e)). All ten cases pass the unchanged MutaKernel check (`rtol=1e-5, atol=1e-6`); the largest measured deviation from the reference is 2.38e-7 absolute (seven-token case, real simulator outputs; the offline bound over all ten cases is the same). In that case the comb outputs were bit-identical to the reference (112 of 112 elements).
- iter 5 produces exactly the same outputs as iter 4. On the seven-token case, which contains a full block, `pre.hex`, `post.hex` and `comb.hex` are identical between the two candidates, so the direct `mls.st`/`mss.st`/`mss.rm` path is bit-exact with the scalar path it replaces.
- The timing model is gem5 Atomic SE: one cycle per instruction plus a second cycle for a four-byte instruction that straddles a four-byte boundary. Memory latency, AME op latency and matrix-unit behaviour are not modeled, so this ranking does not predict timing-mode performance.
- single-block (2 tokens) is 9.99% slower than in iter 4, for the code-layout reason given under Notes, while still 28.54% faster than the original.
