#!/usr/bin/env bash
# 用保存下来的最快通过版完整复跑本组用例，结果写 results/pre_split_mixes/m8/fastest.rerun.json，
# 再与原评测（b4.json）逐组比较。
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.."
PYTHONDONTWRITEBYTECODE=1 /mnt/d/01work/agent/wsl-env/.venv/bin/python -B experiments/mhc_mult_token_block/scripts/evaluate.py --operator pre_split_mixes --m 8 --block 4 \
    --label fastest.rerun --mlir experiments/mhc_mult_token_block/results/pre_split_mixes/m8/fastest.mlir
/mnt/d/01work/agent/wsl-env/.venv/bin/python -B experiments/mhc_mult_token_block/scripts/fastest.py --verify --operator pre_split_mixes --m 8
