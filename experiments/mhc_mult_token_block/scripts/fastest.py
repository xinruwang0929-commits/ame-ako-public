"""每组（算子 × M）保存最快通过版，并用保存下来的文件完整复跑一次，逐组核对 ticks。

  --save    选出本组已测候选里合计 kernel_ticks 最低的全部通过版，逐字节拷贝为
            results/<算子>/m<M>/fastest.mlir，写 rerun.sh，用这个文件完整复跑
            （fastest.rerun.json），再与原评测逐组比较。
  --verify  只做比较：fastest.rerun.json 对本组最快候选的原评测 JSON。

“最快”只看官方指标 kernel_ticks 的合计；并列情况见 REPORT.md。

用法：
  python -B fastest.py --save
  python -B fastest.py --verify --operator pre_split_mixes --m 4
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OPERATORS, RESULTS, sha256_file, write_json
from evaluate import evaluate

GROUPS = [(op, m) for op in ("pre_split_mixes", "pre_big_fuse") for m in (4, 8)]
BLOCKS = (1, 2, 4, 8)
PY = "/mnt/d/01work/agent/wsl-env/.venv/bin/python"
REL = "experiments/mhc_mult_token_block"


def source(op, m, block):
    root = OPERATORS / op / f"m{m}"
    return root / "baseline" / f"{op}.m{m}.b1.mlir" if block == 1 else root / "candidates" / f"{op}.m{m}.b{block}.mlir"


def compare(original, rerun):
    """逐组比较 ticks、指令数、输出哈希和判定。"""
    rows = []
    for a, b in zip(original["cases"], rerun["cases"]):
        same = (a["kernel_ticks"] == b["kernel_ticks"] and a["roi_instructions"] == b["roi_instructions"]
                and a["output_sha256"] == b["output_sha256"] and a["status"] == b["status"] == "pass")
        rows.append({"case": a["case"]["id"], "kernel_ticks": a["kernel_ticks"], "rerun_ticks": b["kernel_ticks"],
                     "identical": same})
    total_same = original["kernel_ticks_total"] == rerun["kernel_ticks_total"]
    return {"all_identical": all(r["identical"] for r in rows) and total_same,
            "kernel_ticks_total": original["kernel_ticks_total"], "rerun_kernel_ticks_total": rerun["kernel_ticks_total"],
            "cases": rows}


def verify(op, m):
    folder = RESULTS / op / f"m{m}"
    record = json.loads((folder / "fastest.json").read_text())
    result = compare(record["original"], json.loads((folder / "fastest.rerun.json").read_text()))
    print(f"{op} m{m}: rerun of results/{op}/m{m}/fastest.mlir (B={record['block']}) identical per case: {result['all_identical']} "
          f"({result['kernel_ticks_total']:,} -> {result['rerun_kernel_ticks_total']:,})")
    return result["all_identical"]


def save(op, m):
    folder = RESULTS / op / f"m{m}"
    reports = {block: json.loads((folder / f"b{block}.json").read_text()) for block in BLOCKS}
    ranked = sorted((block for block, report in reports.items() if report["passed"] and report["scored"]),
                    key=lambda block: reports[block]["kernel_ticks_total"])
    assert ranked, f"{op} m{m}: no passing candidate"
    best = ranked[0]
    fastest = folder / "fastest.mlir"
    shutil.copyfile(source(op, m, best), fastest)
    assert sha256_file(fastest) == reports[best]["mlir_sha256"]
    (folder / "rerun.sh").write_text(f"""#!/usr/bin/env bash
# 用保存下来的最快通过版完整复跑本组用例，结果写 results/{op}/m{m}/fastest.rerun.json，
# 再与原评测（b{best}.json）逐组比较。
set -euo pipefail
cd "$(dirname -- "${{BASH_SOURCE[0]}}")/../../../../.."
PYTHONDONTWRITEBYTECODE=1 {PY} -B {REL}/scripts/evaluate.py --operator {op} --m {m} --block {best} \\
    --label fastest.rerun --mlir {REL}/results/{op}/m{m}/fastest.mlir
{PY} -B {REL}/scripts/fastest.py --verify --operator {op} --m {m}
""")
    with contextlib.redirect_stdout(io.StringIO()):
        rerun = evaluate(op, m, best, fastest, "fastest.rerun")
    result = compare(reports[best], rerun)
    others = {block: {"kernel_ticks_total": reports[block]["kernel_ticks_total"],
                      "instructions": sum(c["roi_instructions"] for c in reports[block]["cases"])} for block in BLOCKS}
    write_json(folder / "fastest.json", {
        "operator": op, "mhc_mult": m, "block": best, "fastest_b": best,
        "label": f"b{best}", "mlir": str(fastest), "mlir_sha256": sha256_file(fastest),
        "source": str(source(op, m, best)), "kernel_ticks_total": reports[best]["kernel_ticks_total"],
        "ranking_by_kernel_ticks": [f"b{block}" for block in ranked], "others": others,
        "rerun_identical": result["all_identical"], "original": reports[best], "rerun_check": result,
    })
    print(f"{op} m{m}: fastest B={best} ({reports[best]['kernel_ticks_total']:,} ticks); rerun from saved file identical: {result['all_identical']}")
    return result["all_identical"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--operator", choices=("pre_split_mixes", "pre_big_fuse"))
    parser.add_argument("--m", type=int, choices=(4, 8))
    args = parser.parse_args()
    if args.save:
        ok = [save(op, m) for op, m in GROUPS]
    else:
        ok = [verify(args.operator, args.m)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
