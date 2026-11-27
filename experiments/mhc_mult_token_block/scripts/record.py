"""一次正式评测之后，把结果追加到 results/ITERATIONS.md。数字全部取自评测 JSON。

用法：
  python -B record.py --operator pre_split_mixes --m 4 --label b2 \
      --parent <父版本> --by AKO4ALL --change "<实际改动>" [--note "<补充>"]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, read_json

LOG = RESULTS / "ITERATIONS.md"


def total(report, key):
    return sum(c.get(key, 0) for c in report["cases"])


def entry(op, m, label, parent, by, change, note=None):
    report = read_json(RESULTS / op / f"m{m}" / f"{label}.json")
    number = len(re.findall(r"(?m)^### exp-\d+", LOG.read_text())) + 1
    lines = [f"### exp-{number} — `{op}` M={m} B={report['block']} — `{label}`", "",
             f"- 父版本：{parent}", f"- 负责方：{by}", f"- 实际改动：{change}",
             f"- MLIR：`{report['mlir']}`（sha256 `{report['mlir_sha256'][:16]}`）"]
    state = f"passed={report['passed']}，完成 {report['completed']}/{report['case_count']}"
    if report["kernel_ticks_total"] is not None:
        state += f"，合计 kernel_ticks = {report['kernel_ticks_total']:,}"
    else:
        state += f"，未全部通过，已计量的 {report['completed']} 组合计 {total(report, 'kernel_ticks'):,}"
    lines.append(f"- 结果：{state}")
    if note:
        lines.append(f"- 备注：{note}")
    lines.append(f"- 指令数：{total(report, 'roi_instructions'):,} 条，跨界取指 {total(report, 'misaligned_fetches'):,} 次；"
                 f"算子代码整体平移 2 字节后的合计 {total(report, 'kernel_ticks_shift2'):,}"
                 f"（布局敏感性诊断，不参与排名）")

    baseline = RESULTS / op / f"m{m}" / "b1.json"
    if label != "b1" and baseline.is_file():
        base_cases = {c["case"]["id"]: c for c in read_json(baseline)["cases"]}
        same = [c["case"]["id"] for c in report["cases"]
                if c.get("output_sha256") == base_cases.get(c["case"]["id"], {}).get("output_sha256")]
        if report["kernel_ticks_total"] is not None and read_json(baseline)["kernel_ticks_total"] is not None:
            base_total = read_json(baseline)["kernel_ticks_total"]
            delta = (report["kernel_ticks_total"] - base_total) / base_total * 100
            lines.append(f"- 相对本组 B=1 基线（{base_total:,}）：{report['kernel_ticks_total']:,}，{delta:+.2f}%（负数表示更快）")
        different = [c["case"]["id"] for c in report["cases"] if c["case"]["id"] not in same]
        lines.append(f"- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：{len(same)}/{len(report['cases'])} 组"
                     + (f"；不一致：{different}" if different else ""))

    lines += ["", "| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |", "|---|---|---|---|---|---|"]
    for c in report["cases"]:
        ticks = c.get("kernel_ticks")
        state = c["status"] if c["status"] == "pass" else f"{c['status']}（阶段 {c.get('failed_stage')}）"
        if ticks is None:
            lines.append(f"| {c['case']['id']} | {c['case']['tokens']} | {state} | — | — | — |")
        else:
            lines.append(f"| {c['case']['id']} | {c['case']['tokens']} | {state} | {ticks:,} | "
                         f"{c.get('roi_instructions', '—')} | {c.get('misaligned_fetches', '—')} |")
    if report["failures"]:
        lines += ["", "失败记录："]
        lines += [f"- {f['case']}：阶段 `{f['stage']}`，状态 {f['status']}：{(f.get('error') or f.get('reason') or '')[:300]}"
                  for f in report["failures"]]
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--by", required=True)
    parser.add_argument("--change", required=True)
    parser.add_argument("--note")
    args = parser.parse_args()
    key = f"`{args.operator}` M={args.m} B="
    for line in LOG.read_text().splitlines():
        if line.startswith("### exp-") and key in line and f"— `{args.label}`" in line:
            raise SystemExit(f"already recorded: {line}")
    with LOG.open("a") as stream:
        stream.write(entry(args.operator, args.m, args.label, args.parent, args.by, args.change, args.note))
    print(f"appended to {LOG}")


if __name__ == "__main__":
    main()
