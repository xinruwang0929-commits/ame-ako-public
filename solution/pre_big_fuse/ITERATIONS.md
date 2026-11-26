# Iteration Log — pre_big_fuse

<!--
Per-iteration template (copy when adding a new iter entry under "## Iterations"):

### Iter N — Short title

- **Parent:** candidate file and run label it was derived from ("original baseline" for iter-1 and iter-2)
- **Hypothesis:** Why this change is expected to help
- **Changes:** What was modified (candidate file)
- **Diagnostics (not used for ranking):** compile inspection / offline numeric emulation / single-case pipeline run, and what they showed
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/<file>.mlir
  - Exit code / `CORRECT` / eight-case MutaKernel: ___
  - kernel_ticks per case (id: ticks): ___
  - Total ticks: ___ (vs parent ___: ___%; vs base ___: ___%)
  - Per-case regressions vs parent: none / list
  - Per-case regressions vs base: none / list
- **Outputs:** post_mix / comb_mix / layer_input under the unchanged criteria; whether they are bit-identical to the parent
- **Analysis:** Why it worked or failed
- **Next:** What to try next

A failed run replaces the Bench block with: failing stage, failing case(s), and how
many cases reached the MutaKernel check (completed cases out of 8).

Append one row per iter to the Summary table below.
Status values: improved / no-change / regression / failed.

Evaluation contract (fixed by the user; do not add or remove flags):
  /mnt/d/01work/agent/wsl-env/.venv/bin/python scripts/pre_big_fuse/validate-pre-big-fuse.py --candidate solution/<file>.mlir
A candidate ranks only if exit code is 0, all eight MutaKernel checks pass and the
run prints `CORRECT=True`. Timing region: gem5 Atomic SE, from the
`_mlir_ciface_pre_big_fuse` wrapper entry to the first instruction back in
`main` (scripts/compare-ame-tiles.py `measure()`).
Case order: original(3) minimum(1) two-tokens-hidden-tail(2)
four-tokens-hidden-aligned(4) five-tokens-zero-pre-scale(5)
six-tokens-zero-post-scale(6) seven-tokens-hidden-tail(7)
eight-tokens-multiple-blocks(8). Numbers in parentheses are token counts.
Offline checks (compile inspection, numeric emulation, single-case pipeline
runs) are diagnostics only. Every formal candidate is evaluated on all eight
cases through the command above, whatever the diagnostics showed.
-->

## Historical baseline record (kept verbatim)

# pre_big_fuse baseline

Use the unchanged `pre_big_fuse.base.mlir` as the starting point. The compile, link and
simulation tools are the existing lab tools and the shared WSL `~/AME_gem5`.
No dependency on `ame-work` at run time. gem5 25.1.1.1-dev, Git revision
`6677b2c8f6e76363050427009d47c5481f9e53bf`, Atomic SE. The interval is from entry into the C
wrapper to the first instruction back in main.

From the lab root:

```bash
/mnt/d/01work/agent/wsl-env/.venv/bin/python scripts/pre_big_fuse/validate-pre-big-fuse.py \
  --candidate solution/pre_big_fuse/pre_big_fuse.base.mlir
```

Freeze cases in `scripts/pre_big_fuse/cases.json`. The original kernel processes
one token per outer iteration; sizes 1–8 also cover full blocks and tails for a
future 2- or 4-token candidate. Hidden sizes cover aligned and non-aligned rows.
Profiles vary scale and bias separately from shape.

MutaKernel checks independent CPU outputs: `post_mix` (tokens × 4 FP32),
`comb_mix` (tokens × 16 FP32), `layer_input` (tokens × hidden BF16).
FP32 rtol=2e-6, atol=2e-7; BF16 raw bits must match exactly. Guest failure,
invalid shape or non-finite values cannot pass. No optimization runs yet.

| Case | Splits | Tokens | Hidden | Profile | Kernel ticks |
|---|---:|---:|---:|---:|---:|
| original | 3 | 3 | 9 | 0 | 57,158,000 |
| minimum | 1 | 1 | 1 | 0 | 17,514,000 |
| two-tokens-hidden-tail | 2 | 2 | 3 | 0 | 35,955,000 |
| four-tokens-hidden-aligned | 4 | 4 | 8 | 0 | 78,592,000 |
| five-tokens-zero-pre-scale | 3 | 5 | 5 | 1 | 92,564,000 |
| six-tokens-zero-post-scale | 5 | 6 | 7 | 2 | 117,250,000 |
| seven-tokens-hidden-tail | 1 | 7 | 11 | 1 | 132,291,000 |
| eight-tokens-multiple-blocks | 5 | 8 | 16 | 2 | 166,887,000 |

All eight passed on both runs. Total: **698,211,000 ticks**.
A temporary candidate that changed the post multiplier from 2 to 3 was
rejected by MutaKernel on `post_mix` in all eight cases. The passing baseline
report was restored by repeating the run. The latest detailed report lives at
`outputs/pre_big_fuse/comparison/suite.json`.


## Summary

| Iter | Parent | Title | Total ticks | vs base | Status |
|------|--------|-------|-------------|---------|--------|
| baseline (rerun) | — | Unmodified original | 698,211,000 | 0.00% | baseline |
| 1 | baseline | 2-token blocking, original tile access | 686,899,000 | -1.62% | improved (minimum +1.59%) |
| 2 | baseline | 4-token blocking, original tile access | 677,479,000 | -2.97% | improved (minimum +1.59%); fastest blocking version |
| 3 | iter 2 | 4-token blocking + tile reuse (scale/bias hoisted) | 674,567,000 | -3.39% | improved total by 0.43%; 4 cases regress vs iter 2 |
| 4 | iter 3 | reload and packing optimizations | 615,740,000 | -11.81% | improved, no per-case regression |
| 5 | iter 4 | guarded direct `mss.st` of the comb tile | 608,932,000 | -12.79% | improved total by 1.11%; 5 cases regress vs iter 4 |
| 6 | iter 5 | Sinkhorn rounds 2–10 on the tile | 258,214,000 | -63.02% | improved, no per-case regression |
| 7 | iter 6 | first-round softmax and post sigmoid with exp2 on the tile | 123,039,000 | -82.38% | improved, no per-case regression |
| final | iter 7 | `pre_big_fuse.mlir`, byte-identical copy of iter-7 | 123,039,000 | -82.38% | final; identical to iter-7 in every case |

## Iterations

### Baseline rerun — Unmodified original reproduces the historical record

- **Parent:** none (reference run).
- **Hypothesis:** None (reproduction run). The unmodified copy has to reproduce the
  recorded per-case ticks and the total of 698,211,000 before any comparison starts.
- **Changes:** None. `kernels/pre_big_fuse/pre_big_fuse.mlir` and
  `solution/pre_big_fuse/pre_big_fuse.base.mlir` are byte-identical
  (sha256 `7a73388d…`); both are untouched.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.base.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 57158000; minimum: 17514000;
    two-tokens-hidden-tail: 35955000; four-tokens-hidden-aligned: 78592000;
    five-tokens-zero-pre-scale: 92564000; six-tokens-zero-post-scale: 117250000;
    seven-tokens-hidden-tail: 132291000; eight-tokens-multiple-blocks: 166887000
  - Total ticks: 698,211,000 (historical record 698,211,000: identical, and every
    case equals the historical table above)
  - Per-case regressions vs parent / vs base: none
- **Outputs:** post_mix, comb_mix and layer_input pass the unchanged criteria in all
  eight cases.
- **Analysis:** The evaluation is deterministic, so there is no per-case difference to
  explain. The timing model, confirmed instruction by instruction on the trace of the
  eight-tokens case: one cycle per instruction plus one cycle for every four-byte
  instruction at an address ≡ 2 (mod 4); memory, floating-point division and the AME
  instructions add no latency. Reducing ticks therefore means reducing the number of
  executed instructions.

  Profile of the eight-tokens case (166,887 cycles, 20,861 per token):

  | Region | cycles per token | share |
  |---|---:|---:|
  | `normalize_axis` (19 calls per token, about 538 cycles each) | 10,221 | 49.0% |
  | `expf` (24 calls per token, about 153 cycles each) | 3,665 | 17.6% |
  | scalar tile packing (split sums over `mul`, zero fill) | 3,119 | 15.0% |
  | `pre_apply_mix` (`pre[k]` reloaded for every hidden element) | 1,836 | 8.8% |
  | first-round softmax, scalar part | 680 | 3.3% |
  | AME section (3 per token, about 64 instructions each, including the backend's tile copies) | 381 | 1.8% |
  | Sinkhorn call sites 332, sigmoid call sites 222, comb copy 207, remainder 198 | 959 | 4.6% |

  The AME section is cheap in this model; the scalar Sinkhorn normalization and the
  `expf` calls hold two thirds of the ticks.
- **Next:** iter-1 (2-token blocking) and iter-2 (4-token blocking), both derived from
  this original.

### Iter 1 — 2-token blocking, original tile access strategy

- **Parent:** original baseline (`pre_big_fuse.base.mlir`, run `baseline`).
- **Hypothesis:** A 4x4 tile can hold the pre (or post) values of four tokens, but the
  original uses only its first row, zero-fills the other three rows of three tiles and
  runs a full AME section for every token. Two tokens per block removes that zero fill
  and runs two AME sections per two tokens for pre/post instead of four. The comb tile
  is one token's 4x4 channel-mixing matrix, so comb keeps one section per token and its
  own Sinkhorn.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step1_2tok.mlir`, built independently
  from the original. The outer loop steps by two tokens with
  `valid = min(2, tokens - t0)`. Every token keeps its own RMS, now stored per row of
  the block. pre/post: tile row r is token t0+r, rows at or above `valid` are zero-filled
  as before, the sigmoid epilogue reads only valid rows, the pre values are kept per row
  and `pre_apply` runs once per token of the block. comb: per token of the block with
  the original pack, AME section and Sinkhorn. Tile packing, the `mls.rm` loads and the
  original `%cfg` seeding are unchanged, so the tile reuse and memory access strategy
  are the original's.
- **Diagnostics (not used for ranking):** compile check through the harness pass list:
  all anchors present, 736 static instructions in `pre_big_fuse` (original: 441).
  Single-case pipeline runs on (3 splits, 3 tokens, hidden 9), (1, 1, 1) and
  (3, 5, hidden 5, profile 1): host reference passed, and the `post_mix`, `comb_mix`
  and `layer_input` hex outputs were bit-identical to the original's in each.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step1_2tok.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 56479000; minimum: 17793000;
    two-tokens-hidden-tail: 35395000; four-tokens-hidden-aligned: 76874000;
    five-tokens-zero-pre-scale: 91429000; six-tokens-zero-post-scale: 115072000;
    seven-tokens-hidden-tail: 130080000; eight-tokens-multiple-blocks: 163777000
  - Total ticks: 686,899,000 (vs parent = original 698,211,000: -1.62%)
  - Per-case regressions vs parent = vs base: minimum (1 token) +279,000 (+1.59%). The other
    7 improve: original -1.19%, two-tokens-hidden-tail -1.56%, four-tokens-hidden-aligned
    -2.19%, five-tokens-zero-pre-scale -1.23%, six-tokens-zero-post-scale -1.86%,
    seven-tokens-hidden-tail -1.67%, eight-tokens-multiple-blocks -1.86%.
- **Outputs:** post_mix, comb_mix and layer_input pass in all eight cases and are
  bit-identical to the original's (diagnostic runs); the floating-point operations per
  element are unchanged.
- **Analysis:** The saving per token is about 389,000 ticks on the eight-tokens case
  (3,110,000 / 8): the zero fill of the pre/post tiles is gone and pre/post share one
  AME section per two tokens. The gain is a little larger than the estimate made from
  the baseline profile, because the zero-filled rows cost more than the AME sections
  they replaced. The single-token case regresses: one token is one block whose tail
  path does the original's work plus the block bookkeeping (`valid`, the RMS stored and
  reloaded per tile, the pre values stored per row), with nothing to amortize it.
- **Next:** iter-2 = 4-token blocking, derived from the same original.

### Iter 2 — 4-token blocking, original tile access strategy

- **Parent:** original baseline (`pre_big_fuse.base.mlir`, run `baseline`), like
  iter-1; the two blocking candidates were derived independently from the same original.
- **Hypothesis:** With four tokens per block the pre/post tile has no unused rows in a
  full block and pre/post run two AME sections per four tokens instead of eight. The
  per-token work (RMS, split sums, `expf`, Sinkhorn) is unchanged.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step1_4tok.mlir`. The same
  derivation as iter-1 with the block size set to 4: the source differs from iter-1's
  only in `%block = arith.constant 4 : index` and in the comments that name the block
  size. Tail blocks of 1, 2 or 3 tokens keep the zero fill and the epilogues read only
  valid rows. Tile packing, the `mls.rm` loads and the original `%cfg` seeding are
  unchanged.
- **Diagnostics (not used for ranking):** compile check through the harness pass list:
  all anchors present, 736 static instructions in `pre_big_fuse`. Single-case pipeline
  runs covering every tail size for a 4-token block, (3 splits, 3 tokens, hidden 9),
  (1, 1, 1), (3, 5, hidden 5, profile 1), (1, 7, hidden 11, profile 1) and
  (5, 6, hidden 7, profile 2): host reference passed, and the `post_mix`, `comb_mix`
  and `layer_input` hex outputs were bit-identical to the original's in each.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step1_4tok.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 55465000; minimum: 17793000;
    two-tokens-hidden-tail: 35391000; four-tokens-hidden-aligned: 75600000;
    five-tokens-zero-pre-scale: 90415000; six-tokens-zero-post-scale: 114054000;
    seven-tokens-hidden-tail: 127532000; eight-tokens-multiple-blocks: 161229000
  - Total ticks: 677,479,000 (vs parent = original 698,211,000: -2.97%)
  - Per-case regressions vs parent = vs base: minimum (1 token) +279,000 (+1.59%). The other
    7 improve: original -2.96%, two-tokens-hidden-tail -1.57%, four-tokens-hidden-aligned
    -3.81%, five-tokens-zero-pre-scale -2.32%, six-tokens-zero-post-scale -2.73%,
    seven-tokens-hidden-tail -3.60%, eight-tokens-multiple-blocks -3.39%.
- **Outputs:** post_mix, comb_mix and layer_input pass in all eight cases and are
  bit-identical to the original's (diagnostic runs).
- **Analysis:** Lower total than iter-1 in every case with more than one token, so the
  4-token block is the blocking version carried forward. The single-token case pays the
  same block bookkeeping as iter-1 (+279,000). A 3-token block (original) gains more
  than a 2-token block (-2.96% against -1.19%) because its pre/post tile has only one
  unused row instead of two. The blocking factor is worth about 3% in total here,
  against roughly 18% for the other operator: in this kernel the AME section is under
  2% of the ticks, so removing sections and zero fill cannot give more.
- **Next:** iter-3 = tile reuse on top of this candidate (scale and bias tiles moved out
  of the token loop).

### Iter 3 — Tile reuse: scale and bias tiles moved out of the token loop

- **Parent:** iter-2 (`pre_big_fuse.step1_4tok.mlir`, run `iter-2`), the passing blocking
  version with the lowest total.
- **Hypothesis:** The scale and bias tiles depend only on the column group, not on the
  token, yet iter-2 repacks them for every tile. Packing and loading them once per
  group removes that work from the token loop.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step2_reuse.mlir`. The column-group
  loop is now the outermost loop. Each group packs its scale and bias tile once (all 16
  elements) and loads both with a single-use type seed. Inside the token-block loop only
  the input tile is packed; the AME section keeps the original `%cfg` seeding and takes
  the reused tiles as operands of `mmul.ew` and `madd.ew`. Each token keeps its own RMS
  and split sums; with the group loop outside, the RMS is now computed inside each
  group. `pre_apply` runs in the pre group right after the block's pre values are
  computed, so the pre values stay in the per-row buffer.
- **Diagnostics (not used for ranking):**
  - Compile check through the harness pass list: all anchors present, 638 static
    instructions in `pre_big_fuse` (iter-2: 736).
  - Tile lifetime in `kernel.dis`: the backend spills both reused tiles to the stack
    right after the group-level `mls.rm` (`mss.1r`) and restores a copy before each use
    (`msettyp` + `mls.1r`, 7 instructions). Each block-level AME section is now
    `msettyp`, two spills of the `%cfg` seed, restores of two seed copies and of the
    scale and bias tiles, then `mls.rm`, `mmul.ew`, `madd.ew`, `mss.rm`: 6 copy
    sequences of 7 instructions and 5 AME instructions, about 47 in place of the
    parent's 8 sequences and 7 AME instructions (about 64).
  - Scalar spills: stack frame 0x1f0 bytes (iter-2: 0x7f0), 19 callee-saved registers
    saved in the prologue (iter-2: 20); no new scalar spill in the loops.
  - Single-case pipeline runs on (3 splits, 3 tokens, hidden 9), (1, 1, 1),
    (3, 5, hidden 5, profile 1), (1, 7, hidden 11, profile 1) and (5, 6, hidden 7,
    profile 2): host reference passed; `post_mix`, `comb_mix` and `layer_input`
    bit-identical to the original's.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step2_reuse.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 54668000; minimum: 18543000;
    two-tokens-hidden-tail: 35566000; four-tokens-hidden-aligned: 76751000;
    five-tokens-zero-pre-scale: 88499000; six-tokens-zero-post-scale: 111023000;
    seven-tokens-hidden-tail: 126850000; eight-tokens-multiple-blocks: 162667000
  - Total ticks: 674,567,000 (vs parent iter-2 677,479,000: -0.43%;
    vs base 698,211,000: -3.39%)
  - Per-case regressions vs parent (iter-2): minimum (1 token) +750,000 (+4.22%);
    two-tokens-hidden-tail (2 tokens) +175,000 (+0.49%);
    four-tokens-hidden-aligned (4 tokens) +1,151,000 (+1.52%);
    eight-tokens-multiple-blocks (8 tokens) +1,438,000 (+0.89%). The other 4 improve:
    original -1.44%, five-tokens-zero-pre-scale -2.12%, six-tokens-zero-post-scale -2.66%,
    seven-tokens-hidden-tail -0.53%.
  - Per-case regressions vs base: minimum (1 token) +1,029,000 (+5.88%). The other 7
    improve: original -4.36%, two-tokens-hidden-tail -1.08%, four-tokens-hidden-aligned
    -2.34%, five-tokens-zero-pre-scale -4.39%, six-tokens-zero-post-scale -5.31%,
    seven-tokens-hidden-tail -4.11%, eight-tokens-multiple-blocks -2.53%.
- **Outputs:** post_mix, comb_mix and layer_input pass in all eight cases and are
  bit-identical to the original's (diagnostic runs).
- **Analysis:** Tile reuse is possible in this kernel and correct, but it is worth only
  0.43% on top of the 4-token block, and four cases get slower than iter-2. It pays
  where there are several blocks (five, six and three tokens: the scale and bias tiles
  are packed once per group instead of once per block). It costs on the cases with a
  single block (1, 2 and 4 tokens), which now run three separate block loops that each
  recompute `valid`, restore the spilled tiles in every AME section, and compute every
  token's RMS three times instead of once because the group loop is outside the block
  loop. The eight-tokens case also regresses: with five splits the two extra RMS
  computations cost roughly 60 cycles per token each, about as much as the packing of
  the one extra block that the reuse saves. Small inputs do regress, as the plan
  expected. The total is still the lowest of the passing candidates, so this is the
  parent of iter-4.
- **Next:** iter-4 = reload and packing optimizations on this candidate: unroll the
  channel loop of `pre_apply` so the pre values are loaded once, restructure the split
  sums, and use single-use seeds in the AME sections.

### Iter 4 — Reload and packing optimizations

- **Parent:** iter-3 (`pre_big_fuse.step2_reuse.mlir`, run `iter-3`).
- **Hypothesis:** After iter-3 most of the non-Sinkhorn ticks are scalar staging: the
  split sums recompute the address of every `mul` element and load one element per
  loop iteration, `pre_apply` reloads the four pre values for every hidden element,
  and every AME section pays six copy sequences because the reused tiles are spilled
  at group level and restored at each use and the `%cfg` seed is used several times.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step3_staging.mlir`, iter-3 plus
  three edits.
  1. Split sums: for each tile row the split loop is now the outer loop with one
     accumulator per channel and the four channels unrolled, so the four contiguous
     `mul` values share one address computation. Each channel still adds the splits in
     order starting from 0.0, so every sum is bit-identical to the original's.
  2. `pre_apply`: the four channels are written out explicitly and the four pre values
     are loaded once per token, outside the hidden loop.
  3. AME sections: every seed is used once (a fresh type seed for each load and for the
     multiply, the product as the seed of the add), and the scale and bias tiles are
     loaded inside the block from the buffers that are still packed once per group.
     No tile value crosses the token-block loop any more.
- **Diagnostics (not used for ranking):**
  - Compile check through the harness pass list: all anchors present, 570 static
    instructions in `pre_big_fuse` (iter-3: 638).
  - Tile copies in `kernel.dis`: none. `mgettyp`, `mls.1r`, `mss.1r` and the
    `amestatus` accesses are all gone (iter-3: 6 `mss.1r`, 8 `mls.1r`, 14 `csrr`,
    14 `csrw`). Each AME section is 10 instructions: three `msettyp` + `mls.rm` pairs,
    `msettyp`, `mmul.ew`, `madd.ew`, `mss.rm` (iter-3: about 47).
  - Split loop: 17 instructions per tile row and split, with four loads at offsets
    0, 4, 8 and 12 and four `fadd.s`; before, each element had its own address
    computation of about 12 instructions.
  - `pre_apply`: four `flw` per token for the pre values instead of four per hidden
    element. With the loads left inside the loop the compiler did not hoist them
    (the loop is emitted as a guard followed by the body), so the hoist is written
    in the MLIR source.
  - Scalar spills: stack frame 704 bytes with 19 saved registers in the prologue
    (iter-3: 496 bytes, 19). The frame is 208 bytes larger although the tile spill
    slots are gone; the function body has 89 static 64-bit load/store instructions
    of the spill-and-descriptor-reload kind against 98 in iter-3, and neither the
    split loop nor the `pre_apply` loop contains a stack reload.
  - Single-case pipeline runs on (3 splits, 3 tokens, hidden 9), (1, 1, 1),
    (3, 5, hidden 5, profile 1), (1, 7, hidden 11, profile 1) and (5, 6, hidden 7,
    profile 2): host reference passed; `post_mix`, `comb_mix` and `layer_input`
    bit-identical to the original's.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step3_staging.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 50575000; minimum: 17179000;
    two-tokens-hidden-tail: 33137000; four-tokens-hidden-aligned: 69814000;
    five-tokens-zero-pre-scale: 81949000; six-tokens-zero-post-scale: 100912000;
    seven-tokens-hidden-tail: 118701000; eight-tokens-multiple-blocks: 143473000
  - Total ticks: 615,740,000 (vs parent iter-3 674,567,000: -8.72%;
    vs base 698,211,000: -11.81%)
  - Per-case regressions vs parent (iter-3): none. All 8 improve: original -7.49%, minimum
    -7.36%, two-tokens-hidden-tail -6.83%, four-tokens-hidden-aligned -9.04%,
    five-tokens-zero-pre-scale -7.40%, six-tokens-zero-post-scale -9.11%,
    seven-tokens-hidden-tail -6.42%, eight-tokens-multiple-blocks -11.80%.
  - Per-case regressions vs base: none. All 8 improve: original -11.52%, minimum -1.91%,
    two-tokens-hidden-tail -7.84%, four-tokens-hidden-aligned -11.17%,
    five-tokens-zero-pre-scale -11.47%, six-tokens-zero-post-scale -13.93%,
    seven-tokens-hidden-tail -10.27%, eight-tokens-multiple-blocks -14.03%.
- **Outputs:** post_mix, comb_mix and layer_input pass in all eight cases and are
  bit-identical to the original's (diagnostic runs).
- **Analysis:** Every case improves against both the parent and the original, and the
  single-token case recovers the regression that blocking and reuse had introduced.
  The gain grows with the split count and the hidden size, which is where the split
  sums and `pre_apply` dominate: eight-tokens (5 splits, hidden 16) gains 11.80%,
  seven-tokens (1 split, hidden 11) 6.42%. The tile copies are gone entirely, which
  makes each AME section cost 10 instructions; this is small in ticks here but it is
  what lets the later candidates add tile operations cheaply.
- **Next:** iter-5 = guarded direct `mss.st` of the comb tile, on this candidate.

### Iter 5 — Direct memory access: guarded `mss.st` of the comb tile

- **Parent:** iter-4 (`pre_big_fuse.step3_staging.mlir`, run `iter-4`).
- **Hypothesis:** After the Sinkhorn the 16 comb values are copied one by one from the
  stack tile to the output matrix: 16 loads and 16 stores with address computations.
  When the output has the plain row-major layout, one AME strided store writes the
  whole 64-byte row.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step3_direct.mlir`, iter-4 plus one
  change. Once per call, `memref.extract_strided_metadata` reads the comb descriptor
  and the direct path is enabled only if `offset == 0`, row stride `== 16` and column
  stride `== 1`. On that path the tile is loaded from the stack and stored with
  `ame.mss.st` at `base + tok*64` with a 16-byte segment stride, which is exactly row
  `tok` of the output (4 segments of 16 bytes, `tok < tokens` from the loop bound,
  4-byte element alignment from the type). Any other descriptor keeps the original
  scalar `memref.store` loop. Nothing else is changed.
- **Diagnostics (not used for ranking):**
  - Compile check through the harness pass list: all anchors present, 565 static
    instructions in `pre_big_fuse` (iter-4: 570); no tile copies.
  - The direct sequence in `kernel.dis` is 9 instructions (`msettyp`, `mls.rm` of the
    stack tile, address, `mss.st`) in place of the 16-iteration copy loop.
  - The harness always passes a plain descriptor, so the formal run only exercises
    the direct path. A diagnostic copy of this candidate with the guard forced to
    false (no `mss.st` in its disassembly) and the candidate itself were each run on
    (3 splits, 3 tokens, hidden 9) and (5, 6, hidden 7, profile 2): host reference
    passed, and `post_mix`, `comb_mix`, `layer_input` were bit-identical to the
    original's in all four runs. Both paths are therefore correct.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step3_direct.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 50958000; minimum: 17418000;
    two-tokens-hidden-tail: 33468000; four-tokens-hidden-aligned: 67978000;
    five-tokens-zero-pre-scale: 82493000; six-tokens-zero-post-scale: 101308000;
    seven-tokens-hidden-tail: 115162000; eight-tokens-multiple-blocks: 140147000
  - Total ticks: 608,932,000 (vs parent iter-4 615,740,000: -1.11%;
    vs base 698,211,000: -12.79%)
  - Per-case regressions vs parent (iter-4): original (3 tokens) +383,000 (+0.76%);
    minimum (1 token) +239,000 (+1.39%); two-tokens-hidden-tail (2 tokens) +331,000
    (+1.00%); five-tokens-zero-pre-scale (5 tokens) +544,000 (+0.66%);
    six-tokens-zero-post-scale (6 tokens) +396,000 (+0.39%). The other 3 improve:
    four-tokens-hidden-aligned -2.63%, seven-tokens-hidden-tail -2.98%,
    eight-tokens-multiple-blocks -2.32%.
  - Per-case regressions vs base: none. All 8 improve: original -10.85%, minimum -0.55%,
    two-tokens-hidden-tail -6.92%, four-tokens-hidden-aligned -13.51%,
    five-tokens-zero-pre-scale -10.88%, six-tokens-zero-post-scale -13.60%,
    seven-tokens-hidden-tail -12.95%, eight-tokens-multiple-blocks -16.02%.
- **Outputs:** post_mix, comb_mix and layer_input pass in all eight cases and are
  bit-identical to the original's (diagnostic runs, both paths).
- **Analysis:** The total is the lowest so far, so this is the parent of iter-6. The
  direct store saves about 140 instructions per token, but five cases are slower than
  iter-4 and the three that improve gain far more per token (eight-tokens: 416,000
  ticks per token, seven-tokens: 506,000) than the removed copy loop can explain. A
  one-cycle-per-instruction model with a penalty for misaligned four-byte instructions
  makes every candidate sensitive to where its loops land relative to 4-byte
  boundaries; the size of these shifts points at code layout rather than at the store
  itself. That explanation is checked against the instruction traces in the note below
  the iteration list.
- **Next:** iter-6 = Sinkhorn rounds 2 to 10 on the tile, on this candidate.

### Iter 6 — Sinkhorn rounds 2 to 10 on the tile

- **Parent:** iter-5 (`pre_big_fuse.step3_direct.mlir`, run `iter-5`).
- **Hypothesis:** After iter 5 the 19 `normalize_axis` calls per token are 58.3% of
  the ticks. Each call reads every element twice through a runtime row/column select.
  On the tile one normalization is `mreduceadd.row` or `.col` (sequential sum,
  broadcast), add epsilon, `mrec.ew`, `mmul.ew`: five instructions.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step4_sinkhorn.mlir`, iter-5 plus
  one change in the comb path. The first round is untouched: scalar stable softmax,
  then `q = e / sum + eps`, then the first column normalization through
  `normalize_axis`. The remaining nine rounds (row then column each) run on the tile:
  the stack tile and an epsilon tile (16 copies of eps, filled once per call) are
  loaded, then nine times `mreduceadd.row` → `madd.ew` with the epsilon tile →
  `mrec.ew` → `mmul.ew`, and the same with `mreduceadd.col`. The final tile goes to
  the guarded `mss.st`; the fallback layout stores the tile to the stack first and
  keeps the scalar copy loop. Order, round count and epsilon position are the
  original's; the division `v / (sum + eps)` is now `v × (1 / (sum + eps))`.
- **Diagnostics (not used for ranking):**
  - Compile check through the harness pass list: all anchors present, 641 static
    instructions in `pre_big_fuse` (iter-5: 565); no tile copies.
  - The Sinkhorn section in `kernel.dis` is 95 instructions: two `msettyp` + `mls.rm`,
    18 × (`msettyp`, `mreduceadd`, `madd.ew`, `mrec.ew`, `mmul.ew`), `mss.st`.
  - Single-case pipeline runs on (3 splits, 3 tokens, hidden 9), (1, 1, 1),
    (3, 5, hidden 5, profile 1), (1, 7, hidden 11, profile 1), (5, 6, hidden 7,
    profile 2) and (5, 8, hidden 16, profile 2): host reference passed in all six;
    `post_mix` and `layer_input` bit-identical to the original's.
  - `comb_mix` of those runs against the host reference, judged with the validator's
    own oracle: largest `|error| / tolerance` 0.149, largest absolute error 1.19e-7.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step4_sinkhorn.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 21353000; minimum: 7353000;
    two-tokens-hidden-tail: 13661000; four-tokens-hidden-aligned: 29157000;
    five-tokens-zero-pre-scale: 33526000; six-tokens-zero-post-scale: 42767000;
    seven-tokens-hidden-tail: 47786000; eight-tokens-multiple-blocks: 62611000
  - Total ticks: 258,214,000 (vs parent iter-5 608,932,000: -57.60%;
    vs base 698,211,000: -63.02%)
  - Per-case regressions vs parent (iter-5): none. All 8 improve: original -58.10%, minimum
    -57.79%, two-tokens-hidden-tail -59.18%, four-tokens-hidden-aligned -57.11%,
    five-tokens-zero-pre-scale -59.36%, six-tokens-zero-post-scale -57.79%,
    seven-tokens-hidden-tail -58.51%, eight-tokens-multiple-blocks -55.32%.
  - Per-case regressions vs base: none. All 8 improve: original -62.64%, minimum -58.02%,
    two-tokens-hidden-tail -62.01%, four-tokens-hidden-aligned -62.90%,
    five-tokens-zero-pre-scale -63.78%, six-tokens-zero-post-scale -63.52%,
    seven-tokens-hidden-tail -63.88%, eight-tokens-multiple-blocks -62.48%.
- **Outputs:** post_mix and layer_input pass in all eight cases and are bit-identical
  to the original's (their code paths are unchanged; diagnostic runs). `comb_mix`
  passes in all eight cases and is the first output whose values differ from the
  original's: the reciprocal-multiply of rounds 2 to 10 changes individual results by
  up to about 1.2e-7, 15% of the tolerance (diagnostic runs).
- **Analysis:** The saving per token is 9.6 to 10.1 million ticks and is almost the
  same in every case, as expected for a change that does not depend on shape: 18
  calls of about 538 cycles each are replaced by 95 instructions. The scalar
  `normalize_axis` remains for the first column normalization (one call per token, and
  the anchor the evaluation entry requires), as does the scalar first round.
- **Next:** iter-7 = first-round softmax and the post sigmoid with `mexp2.ew` and
  `mrec.ew` on the tile; the pre sigmoid stays scalar.

### Iter 7 — First-round softmax and the post sigmoid with exp2 on the tile

- **Parent:** iter-6 (`pre_big_fuse.step4_sinkhorn.mlir`, run `iter-6`).
- **Hypothesis:** After iter 6 the 24 `expf` calls per token are the largest region,
  46.8% of the ticks on the eight-tokens case, and 20 of them (16 in the first-round
  softmax, 4 in the post sigmoid) do not feed the BF16-exact output. On the tile an
  exponential is `mmul.ew` by log2(e) and `mexp2.ew`, and a reciprocal is `mrec.ew`.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step4_exp2.mlir`, iter-6 plus two
  edits of the same kind.
  1. Comb path, first round: the stable softmax runs on the affine tile that is
     already in a register: `mreducemax.row`, `msub.ew` (affine minus the row
     maximum), `mmul.ew` by a log2(e) tile, `mexp2.ew`, `mreduceadd.row`, `mrec.ew`,
     `mmul.ew`, then `madd.ew` with the epsilon tile. The tile is stored to the stack
     for the first column normalization, which is still the scalar `normalize_axis`.
     The epsilon position is the original's (`q = e / sum`, then `q + eps`) and the
     order and number of rounds are untouched.
  2. pre/post path: the post sigmoid is computed on the tile as
     `1 / (1 + 2^(-z log2 e))` with `mmul.ew`, `mexp2.ew`, `madd.ew` and `mrec.ew`,
     stored, then the valid rows are multiplied by 2 and written to `post`. The pre
     sigmoid keeps the scalar `expf` loop because pre feeds the BF16-exact
     `layer_input`.
  The three constant tiles (log2(e), −log2(e), 1) are packed once per call next to
  the epsilon tile. No call without a purpose was added: the one `expf` call site and
  the one `normalize_axis` call left in `pre_big_fuse` are both executed for every
  token.
- **Diagnostics (not used for ranking):**
  - Compile check through the harness pass list: all anchors present, 638 static
    instructions in `pre_big_fuse` (iter-6: 641); no tile copies. The softmax is 23
    instructions.
  - Single-case pipeline runs on (3 splits, 3 tokens, hidden 9), (1, 1, 1),
    (3, 5, hidden 5, profile 1), (1, 7, hidden 11, profile 1), (5, 6, hidden 7,
    profile 2), (5, 8, hidden 16, profile 2), (5, 7, hidden 11, profile 1) and
    (3, 4, hidden 8): host reference passed in all eight; `layer_input` bit-identical
    to the original's in all eight.
  - Against the host reference, judged with the validator's own oracle on those runs:
    largest `|error| / tolerance` for `post_mix` 0.046 and for `comb_mix` 0.175.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.step4_exp2.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 10652000; minimum: 4002000;
    two-tokens-hidden-tail: 6571000; four-tokens-hidden-aligned: 13923000;
    five-tokens-zero-pre-scale: 15167000; six-tokens-zero-post-scale: 20689000;
    seven-tokens-hidden-tail: 20609000; eight-tokens-multiple-blocks: 31426000
  - Total ticks: 123,039,000 (vs parent iter-6 258,214,000: -52.35%;
    vs base 698,211,000: -82.38%)
  - Per-case regressions vs parent (iter-6): none. All 8 improve: original -50.11%, minimum
    -45.57%, two-tokens-hidden-tail -51.90%, four-tokens-hidden-aligned -52.25%,
    five-tokens-zero-pre-scale -54.76%, six-tokens-zero-post-scale -51.62%,
    seven-tokens-hidden-tail -56.87%, eight-tokens-multiple-blocks -49.81%.
  - Per-case regressions vs base: none. All 8 improve: original -81.36%, minimum -77.15%,
    two-tokens-hidden-tail -81.72%, four-tokens-hidden-aligned -82.28%,
    five-tokens-zero-pre-scale -83.61%, six-tokens-zero-post-scale -82.35%,
    seven-tokens-hidden-tail -84.42%, eight-tokens-multiple-blocks -81.17%.
- **Outputs:** `layer_input` passes in all eight cases and is bit-identical to the
  original's (diagnostic runs; its path is unchanged). `post_mix` and `comb_mix` pass
  in all eight cases and differ from the original's: `comb_mix` through the exp2 and
  reciprocal of the first round on top of iter-6's change, `post_mix` through the
  tile sigmoid.
- **Analysis:** The saving per token is 3.35 to 3.90 million ticks: 20 `expf` calls
  (about 3.06 million), the scalar softmax loops and the scalar post sigmoid, against
  about 45 tile instructions per token. This is the lowest total of all candidates,
  so it is the final version.
- **Next:** copy this candidate byte for byte to `pre_big_fuse.mlir` and run the full
  evaluation on that file.

### Final — `solution/pre_big_fuse/pre_big_fuse.mlir`

- **Parent:** iter-7, the candidate with the lowest total of all that pass.
- **Hypothesis:** None (confirmation run). The final file has to reproduce iter-7's numbers.
- **Changes:** `solution/pre_big_fuse/pre_big_fuse.step4_exp2.mlir` copied byte for byte
  to `solution/pre_big_fuse/pre_big_fuse.mlir` (sha256 `eb725e7e…` for both, checked
  with `cmp`). No manual reconstruction.
- **Bench** (`scripts/pre_big_fuse/validate-pre-big-fuse.py`, eight fixed cases from
  `scripts/pre_big_fuse/cases.json`):
  - Candidate: solution/pre_big_fuse/pre_big_fuse.mlir
  - Exit code 0 / `CORRECT=True` / eight-case MutaKernel: 8 of 8 pass
  - kernel_ticks per case: original: 10652000; minimum: 4002000; two-tokens-hidden-tail: 6571000; four-tokens-hidden-aligned: 13923000; five-tokens-zero-pre-scale: 15167000; six-tokens-zero-post-scale: 20689000; seven-tokens-hidden-tail: 20609000; eight-tokens-multiple-blocks: 31426000
  - Total ticks: 123,039,000 (vs parent iter-7 123,039,000: identical in
    every case; vs base 698,211,000: -82.38%; the original
    takes 5.67x the ticks)
  - Per-case regressions vs parent / vs base: none
- **Outputs:** as in iter 7. `layer_input` passes and is bit-identical to the
  original's (diagnostic runs); `post_mix` and `comb_mix` pass under the unchanged
  FP32 tolerance.
- **Analysis:** Identical to iter-7 in every case, so the evaluation is repeatable and
  the final file is the tested code.

## Notes

### Why five cases are slower than in iter 4

A traced diagnostic run of the two already-tested candidates on five cases (the same
pipeline script and environment as the validator, no new candidate, `suite.json`
untouched) reproduces the suite numbers exactly:

| Case (tokens) | iter-4 instrs | penalized fetches | cycles | iter-5 instrs | penalized fetches | cycles |
|---------------|--------------:|------------------:|-------:|--------------:|------------------:|-------:|
| minimum (1) | 14,402 | 2,777 | 17,179 | 14,239 | 3,179 | 17,418 |
| two-tokens-hidden-tail (2) | 27,662 | 5,475 | 33,137 | 27,383 | 6,085 | 33,468 |
| four-tokens-hidden-aligned (4) | 55,831 | 13,983 | 69,814 | 55,316 | 12,662 | 67,978 |
| five-tokens-zero-pre-scale (5) | 68,143 | 13,806 | 81,949 | 67,522 | 14,971 | 82,493 |
| eight-tokens-multiple-blocks (8) | 114,714 | 28,760 | 143,473 | 113,689 | 26,459 | 140,147 |

"Penalized fetches" are executed four-byte instructions at an address ≡ 2 (mod 4);
cycles = instructions + penalized fetches.

The direct store removes instructions in every case, 163 in the single-token case and
1,025 in the eight-token case. What decides the sign of the per-case change is the
number of penalized fetches: +402, +610 and +1,165 in the three traced cases that
regress against iter 4. When the function changed, the loops after the store moved
relative to the 4-byte boundaries and more of their four-byte instructions now straddle
one. The regressions against iter 4 are therefore a code-layout effect of this timing
model, not extra work, and differences of a few hundred thousand ticks between
candidates should not be over-read.

### Profile after iter 5 (eight-tokens case, 140,147 cycles)

| Region | cycles | share |
|---|---:|---:|
| `normalize_axis` (19 calls per token) | 81,696 | 58.3% |
| `expf` (24 calls per token: 16 softmax, 8 sigmoid) | 29,316 | 20.9% |
| `pre_big_fuse` body: `pre_apply`, split sums, scalar softmax loops, sigmoid loops | 29,135 | 20.8% |

The two callees hold 79.2% of the ticks, so the two follow-up experiments keep their
targets: iter-6 replaces 18 of the 19 `normalize_axis` calls per token, iter-7 the 16
softmax `expf` calls and the 4 `expf` calls of the post sigmoid. No other region is
larger, so the plan's choice stands.

## Result

### Ranking

All listed runs: exit code 0, `CORRECT=True`, 8 of 8 cases pass. "vs parent" compares the
eight-case totals of a candidate and of the candidate it was derived from.

| Rank | Candidate | Parent | Total ticks | vs parent | vs original |
|------|-----------|--------|------------:|----------:|------------:|
| 1 | iter-7 = final | iter-6 | 123,039,000 | -52.35% | -82.38% |
| 2 | iter-6 | iter-5 | 258,214,000 | -57.60% | -63.02% |
| 3 | iter-5 | iter-4 | 608,932,000 | -1.11% | -12.79% |
| 4 | iter-4 | iter-3 | 615,740,000 | -8.72% | -11.81% |
| 5 | iter-3 | iter-2 | 674,567,000 | -0.43% | -3.39% |
| 6 | iter-2 | baseline | 677,479,000 | -2.97% | -2.97% |
| 7 | iter-1 | baseline | 686,899,000 | -1.62% | -1.62% |
| — | Original (`pre_big_fuse.base.mlir`) | — | 698,211,000 | — | 0.00% |

No candidate failed to compile, simulate or validate. The rerun of the unmodified
original reproduced the recorded 698,211,000 in every case.

### Per-case kernel_ticks (thousands; percent against the original)

| Case (tokens) | Original | iter-1 | iter-2 | iter-3 | iter-4 | iter-5 | iter-6 | iter-7 | final |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| original (3) | 57,158 | 56,479 (-1.19%) | 55,465 (-2.96%) | 54,668 (-4.36%) | 50,575 (-11.52%) | 50,958 (-10.85%) | 21,353 (-62.64%) | 10,652 (-81.36%) | 10,652 (-81.36%) |
| minimum (1) | 17,514 | **17,793 (+1.59%)** | **17,793 (+1.59%)** | **18,543 (+5.88%)** | 17,179 (-1.91%) | 17,418 (-0.55%) | 7,353 (-58.02%) | 4,002 (-77.15%) | 4,002 (-77.15%) |
| two-tokens-hidden-tail (2) | 35,955 | 35,395 (-1.56%) | 35,391 (-1.57%) | 35,566 (-1.08%) | 33,137 (-7.84%) | 33,468 (-6.92%) | 13,661 (-62.01%) | 6,571 (-81.72%) | 6,571 (-81.72%) |
| four-tokens-hidden-aligned (4) | 78,592 | 76,874 (-2.19%) | 75,600 (-3.81%) | 76,751 (-2.34%) | 69,814 (-11.17%) | 67,978 (-13.51%) | 29,157 (-62.90%) | 13,923 (-82.28%) | 13,923 (-82.28%) |
| five-tokens-zero-pre-scale (5) | 92,564 | 91,429 (-1.23%) | 90,415 (-2.32%) | 88,499 (-4.39%) | 81,949 (-11.47%) | 82,493 (-10.88%) | 33,526 (-63.78%) | 15,167 (-83.61%) | 15,167 (-83.61%) |
| six-tokens-zero-post-scale (6) | 117,250 | 115,072 (-1.86%) | 114,054 (-2.73%) | 111,023 (-5.31%) | 100,912 (-13.93%) | 101,308 (-13.60%) | 42,767 (-63.52%) | 20,689 (-82.35%) | 20,689 (-82.35%) |
| seven-tokens-hidden-tail (7) | 132,291 | 130,080 (-1.67%) | 127,532 (-3.60%) | 126,850 (-4.11%) | 118,701 (-10.27%) | 115,162 (-12.95%) | 47,786 (-63.88%) | 20,609 (-84.42%) | 20,609 (-84.42%) |
| eight-tokens-multiple-blocks (8) | 166,887 | 163,777 (-1.86%) | 161,229 (-3.39%) | 162,667 (-2.53%) | 143,473 (-14.03%) | 140,147 (-16.02%) | 62,611 (-62.48%) | 31,426 (-81.17%) | 31,426 (-81.17%) |
| **Total** | **698,211** | **686,899 (-1.62%)** | **677,479 (-2.97%)** | **674,567 (-3.39%)** | **615,740 (-11.81%)** | **608,932 (-12.79%)** | **258,214 (-63.02%)** | **123,039 (-82.38%)** | **123,039 (-82.38%)** |

Regressions against the original are in bold: the single-token case in the two
blocking candidates (+1.59%) and in the tile-reuse candidate (+5.88%). None in
iter-4 to iter-7 or in the final run.

### Per-case regressions against the parent candidate

| Candidate | Parent | Cases slower than the parent |
|-----------|--------|------------------------------|
| iter-1 | baseline | minimum (1 token) +1.59% |
| iter-2 | baseline | minimum (1 token) +1.59% |
| iter-3 | iter-2 | minimum (1 token) +4.22%; two-tokens-hidden-tail (2 tokens) +0.49%; four-tokens-hidden-aligned (4 tokens) +1.52%; eight-tokens-multiple-blocks (8 tokens) +0.89% |
| iter-4 | iter-3 | none |
| iter-5 | iter-4 | original (3 tokens) +0.76%; minimum (1 token) +1.39%; two-tokens-hidden-tail (2 tokens) +1.00%; five-tokens-zero-pre-scale (5 tokens) +0.66%; six-tokens-zero-post-scale (6 tokens) +0.39% |
| iter-6 | iter-5 | none |
| iter-7 | iter-6 | none |

### What each factor is worth here

- 2-token blocking alone: -1.62%. 4-token blocking alone: -2.97%.
- Tile reuse on top of 4-token blocking: -0.43%. It pays only when there are several blocks and costs on single-block inputs.
- Reload and packing optimizations: -8.72%; the only step before the follow-ups that removes the regressions.
- Guarded direct `mss.st` of comb: -1.11%.
- Sinkhorn rounds 2–10 on the tile: -57.60%.
- First-round softmax and post sigmoid with exp2 on the tile: -52.35%.

The first four factors together reduce the original by 12.79%; the two follow-ups remove a
further 79.79% of what remains. This matches the baseline profile: the AME
section was under 2% of the ticks, and the scalar Sinkhorn normalization and the
`expf` calls held two thirds.

### Changes retained in the final file

1. 4-token blocking (iter-2): the pre and post tiles carry up to four tokens on four rows; comb keeps one 4x4 tile and its own Sinkhorn per token; tail blocks of 1 to 3 tokens zero-fill the unused rows and write only valid rows.
2. Tile reuse (iter-3): the scale and bias tiles are packed once per column group; the column-group loop is the outermost loop.
3. Reload and packing optimizations (iter-4): split sums with one accumulator per channel and the split loop outside; the four pre values loaded once per token; single-use seeds and in-block tile loads, so the backend emits no tile copies.
4. Guarded direct access (iter-5): the comb row is written with `mss.st` when the descriptor has offset 0 and strides 16 and 1; any other layout keeps the scalar copy loop.
5. Sinkhorn rounds 2–10 on the tile (iter-6): `mreduceadd.row`/`.col`, add epsilon, `mrec.ew`, `mmul.ew`; the first softmax round and the first column normalization stay scalar.
6. exp2 on the tile (iter-7): the first-round softmax (`mreducemax.row`, `msub.ew`, `mmul.ew`, `mexp2.ew`, `mreduceadd.row`, `mrec.ew`, then add epsilon) and the post sigmoid; the pre sigmoid stays on the scalar `expf`.

Fixed throughout: operator signature and input/output semantics, `mhc_mult=4`, 4x4 FP32
AME tiles, the three epsilons of 1e-6, post multiplier 2, 10 Sinkhorn rounds with the
original order and epsilon positions, the compiler, the gem5 configuration, the timing
region, the cases and the MutaKernel criteria.

### Caveats

- `comb_mix` (from iter-6 on) and `post_mix` (from iter-7 on) are not bit-identical to
  the original's. The divisions became multiplications by a correctly rounded
  reciprocal, and the comb exponentials and the post sigmoid are evaluated as
  `2^(x · log2 e)` instead of the driver's `expf`. On diagnostic runs against the host
  reference, judged with the validator's oracle, the largest `|error| / tolerance` is
  0.175 for `comb_mix` and 0.046 for `post_mix`; all eight cases pass the unchanged
  tolerance `rtol=2e-6, atol=2e-7`. `layer_input` is bit-identical to the original's in
  every diagnostic run because the pre sigmoid was left unchanged.
- The timing model is gem5 Atomic SE: one cycle per instruction plus one cycle for a
  four-byte instruction that straddles a 4-byte boundary. Memory latency, AME
  instruction latency and matrix-unit behaviour are not modeled, so one tile
  instruction costs the same as one scalar instruction. This ranking therefore does
  not predict timing-mode performance.
- Because of the misalignment penalty, results depend on code layout: the direct
  store (iter-5) removes instructions in every case yet makes five cases slower than
  its parent (see Notes). Differences of a few hundred thousand ticks between
  candidates should not be over-read.
- The direct-store fallback (any descriptor other than offset 0 and strides 16 and
  1) is never executed by the harness. It was checked in a diagnostic run with the
  guard forced to false.
- Not changed: since iter-3 the column-group loop is outside the token loop, so each
  token's RMS is computed once per group (three times per token) instead of once.
  Removing that is outside the approved scope of the iterations.
- The evaluation entry requires `normalize_axis`, a call to it and an `expf` call to
  exist in the compiled kernel. The final file keeps them on paths that run for
  every token (the first column normalization and the pre sigmoid); no call was
  added just to satisfy that check.
