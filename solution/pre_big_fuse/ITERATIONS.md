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
  - Per-case regressions vs parent = vs base: minimum (1 token) +279,000 (+1.59%).
    The other seven improve: original -1.19%, two-tokens-hidden-tail -1.56%,
    four-tokens-hidden-aligned -2.19%, five-tokens-zero-pre-scale -1.23%,
    six-tokens-zero-post-scale -1.86%, seven-tokens-hidden-tail -1.67%,
    eight-tokens-multiple-blocks -1.86%.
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
  - Per-case regressions vs parent = vs base: minimum (1 token) +279,000 (+1.59%).
    The other seven improve: original -2.96%, two-tokens-hidden-tail -1.57%,
    four-tokens-hidden-aligned -3.81%, five-tokens-zero-pre-scale -2.32%,
    six-tokens-zero-post-scale -2.73%, seven-tokens-hidden-tail -3.60%,
    eight-tokens-multiple-blocks -3.39%.
  - Against iter-1, the other blocking candidate (686,899,000): -9,420,000 (-1.37%),
    lower in every multi-token case and equal in the single-token case.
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
