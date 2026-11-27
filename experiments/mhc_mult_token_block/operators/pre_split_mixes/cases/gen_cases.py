"""生成 pre_split_mixes 的用例（M=4 与 M=8 配对，只改宽度）。

用法：python -B gen_cases.py            写 cases.json
      python -B gen_cases.py --freeze   写 cases.json 并在 FROZEN.json 记录 sha256

输入没有随机种子：x 由整数取模公式生成，scale 和 bias 取历史用例的 (scale, bias) 组合。
历史 bias 是 24 个手写值，M=8 用循环延拓：bias8[j] = bias24[j % 24]。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
HISTORICAL = REPO / "scripts/pre_split_mixes/cases.json"

# 历史 (scale, bias) 组合的来源用例。
VARIANTS = {
    "A": "legacy-tail",
    "B": "four-tokens-zero-pre-scale",
    "C": "five-tokens-zero-post-scale",
    "D": "six-tokens-zero-comb-scale",
    "E": "seven-tokens-mixed-scales",
}
# (标识, token 数, x 分布, scale/bias 组合, 是否四象限)
PLAN = [
    ("single-token", 1, 1, "A", False),
    ("two-tokens", 2, 1, "A", False),
    ("three-tokens-tail-b2", 3, 0, "A", False),
    ("four-tokens-full-b4", 4, 0, "B", False),
    ("five-tokens", 5, 0, "C", False),
    ("seven-tokens", 7, 0, "D", False),
    ("eight-tokens-full-b8", 8, 1, "E", False),
    ("nine-tokens-tail-b8", 9, 2, "A", False),
    ("eleven-tokens-tail-b8", 11, 1, "B", False),
    ("thirteen-tokens-quadrant", 13, 0, "A", True),
    ("fourteen-tokens-tail-b4", 14, 2, "C", False),
    ("sixteen-tokens-multi-full", 16, 1, "D", False),
    ("seventeen-tokens-multi-tail", 17, 0, "E", False),
]


def bias_for(bias24, m, quadrant):
    width = m * m + 2 * m
    bias = [bias24[j % 24] for j in range(width)]
    if quadrant:
        for j in range(2 * m, width):
            row, col = divmod(j - 2 * m, m)
            bias[j] = bias[j] + (2.0 if row < m // 2 else -2.0) + (1.0 if col < m // 2 else -1.0)
    return bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    historical = {case["id"]: case for case in json.loads(HISTORICAL.read_text())}
    cases = {"m4": [], "m8": []}
    for name, tokens, xprofile, variant, quadrant in PLAN:
        source = historical[VARIANTS[variant]]
        for m in (4, 8):
            cases[f"m{m}"].append({
                "id": name, "tokens": tokens, "xprofile": xprofile,
                "mhc_scale": list(source["mhc_scale"]), "mhc_base": bias_for(source["mhc_base"], m, quadrant),
                "quadrant": quadrant,
            })
    text = json.dumps({
        "operator": "pre_split_mixes",
        "x_rules": {
            "0": "((r*13 + c*3) % 29 - 14) / 8",
            "1": "((r*7 + c*11) % 31 - 15) / 16",
            "2": "((r*17 + c*5) % 23 - 11) * 4",
        },
        "bias_rule": "历史 24 值循环延拓 bias[j % 24]；四象限用例在 comb 区（j >= 2M）加 (行 < M/2 ? +2 : -2) + (列 < M/2 ? +1 : -1)",
        "variants": VARIANTS, "cases": cases,
    }, indent=1) + "\n"
    (HERE / "cases.json").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if args.freeze:
        (HERE / "FROZEN.json").write_text(json.dumps({
            "cases_sha256": digest,
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frozen": True,
        }, indent=1) + "\n")
    print(f"cases.json sha256 {digest}{' (frozen)' if args.freeze else ''}: "
          + ", ".join(f"m{m}={len(cases[f'm{m}'])} cases, tokens={sum(c['tokens'] for c in cases[f'm{m}'])}" for m in (4, 8)))


if __name__ == "__main__":
    main()
