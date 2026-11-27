#!/usr/bin/env bash
# 一个候选的三步：正式评测 → 追加 results/ITERATIONS.md → 定点提交。三步之间不做别的分析。
# 评测未全部通过时照常记录和提交（失败如实记录）。
# 用法（在仓库根目录执行）：
#   bash experiments/mhc_mult_token_block/scripts/cycle.sh <算子> <M> <B> <MLIR 路径> \
#       "<父版本>" "<实际改动>" "<提交标题>" [一并提交的其它路径...]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exp="$(dirname -- "$here")"
op="$1"; m="$2"; block="$3"; mlir="$4"; parent="$5"; change="$6"; subject="$7"
shift 7
py=/mnt/d/01work/agent/wsl-env/.venv/bin/python
label="b$block"

"$py" -B "$here/evaluate.py" --operator "$op" --m "$m" --block "$block" --label "$label" --mlir "$mlir" || true
"$py" -B "$here/record.py" --operator "$op" --m "$m" --label "$label" --parent "$parent" --by AKO4ALL --change "$change"
result="$("$py" -B "$here/summary_line.py" "$exp/results/$op/m$m/$label.json")"
git add -- "$mlir" "$exp/results/$op/m$m/$label.json" "$exp/results/ITERATIONS.md" "$@"
git -c user.name="AME Local Lab" -c user.email="ame-lab@example.invalid" commit -q -m "$subject - $result

Co-Authored-By: Claude Code <noreply@anthropic.com>"
git log --oneline -1
