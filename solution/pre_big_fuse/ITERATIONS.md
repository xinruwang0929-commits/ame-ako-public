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
