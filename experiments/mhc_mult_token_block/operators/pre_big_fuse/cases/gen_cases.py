"""生成 pre_big_fuse 的用例（M=4 与 M=8 配对，只改通道数和宽度）。

用法：python -B gen_cases.py            写 cases.json
      python -B gen_cases.py --freeze   写 cases.json 并在 FROZEN.json 记录 sha256

输入没有随机种子：mul、sq、residual、scale、bias 都由现有驱动的公式生成。
profile 0/1/2 对应三组 scale：(0.5, -0.75, 1.25)、(0, 1.5, -0.5)、(-1.25, 0, 2)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (标识, 分片数, token 数, hidden, profile, 是否四象限)
PLAN = [
    ("single-token", 1, 1, 1, 0, False),
    ("two-tokens", 2, 2, 3, 0, False),
    ("three-tokens-tail-b4", 3, 3, 9, 0, False),
    ("four-tokens-full-b4", 4, 4, 8, 0, False),
    ("five-tokens", 3, 5, 5, 1, False),
    ("seven-tokens", 1, 7, 11, 1, False),
    ("eight-tokens-full-b8", 5, 8, 16, 2, False),
    ("nine-tokens-tail-b8", 2, 9, 7, 2, False),
    ("eleven-tokens-tail-b8", 4, 11, 13, 0, False),
    ("thirteen-tokens-quadrant", 3, 13, 6, 0, True),
    ("fourteen-tokens-tail-b4", 5, 14, 12, 1, False),
    ("sixteen-tokens-multi-full", 2, 16, 16, 2, False),
    ("seventeen-tokens-multi-tail", 1, 17, 1, 1, False),
]
FIELDS = ("splits", "tokens", "hidden", "profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    cases = {"m4": [], "m8": []}
    for name, *values, quadrant in PLAN:
        for m in (4, 8):
            cases[f"m{m}"].append({"id": name, **dict(zip(FIELDS, values)), "quadrant": quadrant})
    text = json.dumps({
        "operator": "pre_big_fuse",
        "numerics": {"rms_eps": 1e-6, "pre_eps": 1e-6, "sinkhorn_eps": 1e-6, "post_mult": 2, "sinkhorn_repeat": 10},
        "bias_rule": "profile 0: (j % 9 - 4) / 16；其它: ((j*(profile+4) + profile) % 23 - 11) / 8；四象限用例在 comb 区（j >= 2M）加 (行 < M/2 ? +2 : -2) + (列 < M/2 ? +1 : -1)",
        "cases": cases,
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
