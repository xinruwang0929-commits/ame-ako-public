"""负对照：故意写错的实现必须被 MutaKernel 判错。

走与正式评测完全相同的流水线（evaluate.evaluate），结果写进 results/mutation/<名字>.json，不参与排名。
每个负对照写明期望：all = 所有用例都必须判错；tail = N 不是块大小整数倍的用例必须判错，
其余用例应当照常通过。

用法：python -B mutation_check.py [--only 名字[,名字]]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, RESULTS, write_json
from evaluate import evaluate

MUTANTS = [
    ("big_fuse-m8-tile-sinkhorn", "pre_big_fuse", 8, 1, "all",
     "M=8 的 comb 按四个 4×4 象限各自做 softmax 和 Sinkhorn，不合并跨 tile 的归约"),
    ("split-m8-swap-comb-halves", "pre_split_mixes", 8, 1, "all", "M=8 的 comb 左右两个列块写反"),
    ("big_fuse-m8-swap-comb-halves", "pre_big_fuse", 8, 1, "all", "M=8 的 comb 左右两个列块写反"),
    ("split-m8-b4-drop-tail", "pre_split_mixes", 8, 4, "tail", "B=4 只处理完整的块，漏写尾块"),
    ("big_fuse-m8-b4-drop-tail", "pre_big_fuse", 8, 4, "tail", "B=4 只处理完整的块，漏写尾块"),
]


def run(name, op, m, block, mode, description):
    report = evaluate(op, m, block, EXP / "mutation" / f"{name}.mlir", f"mutant-{name}",
                      out=RESULTS / "mutation" / f"{name}.json")
    observed = []
    for case in report["cases"]:
        tokens = case["case"]["tokens"]
        must_fail = mode == "all" or tokens % block != 0
        want = "fail" if must_fail else "pass"
        observed.append({"case": case["case"]["id"], "tokens": tokens, "expected": want,
                         "observed": case["status"], "ok": case["status"] == want,
                         "reason": case.get("reason") or case.get("error")})
    return {
        "name": name, "operator": op, "mhc_mult": m, "block": block, "mode": mode, "description": description,
        "mlir": report["mlir"], "mlir_sha256": report["mlir_sha256"], "cases_sha256": report["cases_sha256"],
        "detected": all(item["ok"] for item in observed), "cases": observed,
        "must_fail_cases": sum(1 for item in observed if item["expected"] == "fail"),
        "failed_as_expected": sum(1 for item in observed if item["expected"] == "fail" and item["observed"] == "fail"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only")
    args = parser.parse_args()
    selected = [item for item in MUTANTS if not args.only or item[0] in args.only.split(",")]
    results = [run(*item) for item in selected]
    path = RESULTS / "mutation" / "summary.json"
    previous = {item["name"]: item for item in (__import__("json").loads(path.read_text()) if path.is_file() else [])}
    previous.update({item["name"]: item for item in results})
    ordered = [previous[item[0]] for item in MUTANTS if item[0] in previous]
    write_json(path, ordered)
    bad = 0
    for item in ordered:
        bad += not item["detected"]
        print(f"{item['name']:30s} detected={item['detected']} must-fail cases judged wrong: "
              f"{item['failed_as_expected']}/{item['must_fail_cases']}")
        for case in item["cases"]:
            if not case["ok"]:
                print(f"   UNEXPECTED {case['case']}: expected {case['expected']}, observed {case['observed']}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
