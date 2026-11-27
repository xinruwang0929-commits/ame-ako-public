"""指令流归因：用保留的指令跟踪比较同一组里 B=1/2/4/8 的算子函数。

需要的指令跟踪由本脚本按需用 evaluate.py --keep-trace 生成（标签 trace-b<B>，用例见 CASES，结果不计分）。本脚本：
1. 每条静态指令的执行次数、所属函数、是否跨界取指；
2. 按执行次数分层：固定（1 次）、每 token（16 的倍数）、每块或每子块（4 的倍数）、其余（外层循环和出口路径）；
3. B=8 与 B=4 的块体对比：块体指令（执行次数是 4 的倍数）的动态轮廓是否相同，静态助记符序列有多相似；
4. 逐函数的动态指令数和跨界取指数。

结果写 results/attribution/<算子>_m<M>.json 和 results/attribution/<算子>_m<M>.md。

用法：python -B trace_compare.py
"""
from __future__ import annotations

import collections
import contextlib
import difflib
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OPERATORS as OP_ROOT, RESULTS, RUNS, read_json, write_json
import pipeline

OPERATORS = ("pre_split_mixes", "pre_big_fuse")
MULTS = (4, 8)
BLOCKS = (1, 2, 4, 8)
CASES = {"single-token": 1, "eight-tokens-full-b8": 8, "nine-tokens-tail-b8": 9, "sixteen-tokens-multi-full": 16}
OUT = RESULTS / "attribution"
TOKENS = 16


def pc_profile(run, kernel):
    """算子区间内每条静态指令的执行次数、所属函数、是否跨界取指。"""
    starts_map = pipeline.function_map(run)
    entry = f"_mlir_ciface_{kernel}"
    profile = {}
    inside = False
    with (run / "m5out" / "exec.log").open() as stream:
        for line in stream:
            match = pipeline.TRACE_LINE.match(line)
            if not match:
                continue
            pc, symbol = int(match[2], 16), match[3]
            if not inside:
                inside = symbol == entry
                if not inside:
                    continue
            if symbol.startswith("main+"):
                break
            owner = pipeline.owner_of(symbol, pc, starts_map)
            item = profile.setdefault(pc, {"count": 0, "owner": owner, "text": match[4].strip(), "misaligned": 0})
            item["count"] += 1
            item["misaligned"] += pc % 4 == 2 and not match[4].startswith("c_")
    return profile


LEVELS = ("fixed", "token", "block", "outer", "irregular")


def level(count, tokens, block):
    """按执行次数分层：固定（1 次）、每 token、每块（B=8 时是每子块）、每个外层块（仅 B=8）、其它。"""
    if count == 1:
        return "fixed"
    if count % tokens == 0:
        return "token"
    if count % -(-tokens // min(block, 4)) == 0:
        return "block"
    if block == 8 and count % -(-tokens // 8) == 0:
        return "outer"
    return "irregular"


def levels(profile, kernel, tokens, block):
    """算子函数自己的指令按层汇总。"""
    out = {name: {"static": 0, "dynamic": 0, "misaligned": 0} for name in LEVELS}
    for pc, item in profile.items():
        if item["owner"] != kernel:
            continue
        bucket = out[level(item["count"], tokens, block)]
        bucket["static"] += 1
        bucket["dynamic"] += item["count"]
        bucket["misaligned"] += item["misaligned"]
    return out


def listed(profile, kernel, tokens, block, wanted):
    """某一层的指令清单（地址顺序）。"""
    return [{"text": item["text"], "count": item["count"]} for pc, item in sorted(profile.items())
            if item["owner"] == kernel and level(item["count"], tokens, block) in wanted]


def body(profile, kernel):
    """块体：执行次数是 4 的倍数的指令（每块或每子块至少一次，含每 token 的指令）。"""
    return {pc: item for pc, item in profile.items() if item["owner"] == kernel and item["count"] % 4 == 0}


def compare_bodies(four, eight, kernel):
    left, right = body(four, kernel), body(eight, kernel)
    profile = lambda items: collections.Counter((item["text"], item["count"]) for item in items.values())
    only_left, only_right = profile(left) - profile(right), profile(right) - profile(left)
    seq = lambda items: [item["text"] for _, item in sorted(items.items())]
    mnemonics = lambda items: [item["text"].split(" ")[0] for _, item in sorted(items.items())]
    return {
        "body_static_b4": len(left), "body_static_b8": len(right),
        "body_dynamic_b4": sum(i["count"] for i in left.values()),
        "body_dynamic_b8": sum(i["count"] for i in right.values()),
        "dynamic_profile_identical": not only_left and not only_right,
        "only_in_b4": [{"text": text, "count": count} for (text, count), n in only_left.items() for _ in range(n)],
        "only_in_b8": [{"text": text, "count": count} for (text, count), n in only_right.items() for _ in range(n)],
        "text_sequence_similarity": round(difflib.SequenceMatcher(None, seq(left), seq(right), autojunk=False).ratio(), 4),
        "mnemonic_sequence_similarity": round(difflib.SequenceMatcher(None, mnemonics(left), mnemonics(right), autojunk=False).ratio(), 4),
    }


def functions(profile):
    out = collections.defaultdict(lambda: {"dynamic": 0, "misaligned": 0, "static": 0})
    for item in profile.values():
        row = out[item["owner"]]
        row["dynamic"] += item["count"]
        row["misaligned"] += item["misaligned"]
        row["static"] += 1
    return dict(out)


PROBE_TOKENS = (8, 9, 11, 16)


def candidate(op, m, block):
    root = OP_ROOT / op / f"m{m}"
    return root / "baseline" / f"{op}.m{m}.b1.mlir" if block == 1 else root / "candidates" / f"{op}.m{m}.b{block}.mlir"


def probe_cases(op, m):
    """尾块开销探针：N = 8、9、11、16，其它参数相同。N = 8、16 没有尾块，N = 9、11 带 1 个、3 个 token 的尾块。"""
    if op == "pre_big_fuse":
        return [{"id": f"tail-probe-{n}", "splits": 3, "tokens": n, "hidden": 8, "profile": 0, "quadrant": False}
                for n in PROBE_TOKENS]
    from evaluate import load_opspec
    base = next(case for case in load_opspec(op).cases(m) if case["id"] == "three-tokens-tail-b2")
    return [{"id": f"tail-probe-{n}", "tokens": n, "xprofile": base["xprofile"], "mhc_scale": base["mhc_scale"],
             "mhc_base": base["mhc_base"], "quadrant": False} for n in PROBE_TOKENS]


def tail_probes(op, m, block):
    """跑（或复用）尾块探针，返回每个 N 的记录。探针不属于冻结用例，不参与排名。"""
    path = RUNS / "_attribution" / f"tail_{op}_m{m}_b{block}.json"
    if not path.is_file():
        from evaluate import evaluate
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate(op, m, block, candidate(op, m, block), f"tail-probe-b{block}", out=path,
                     probe_cases=probe_cases(op, m))
    report = read_json(path)
    assert report["passed"], f"tail probe failed: {path}"
    return {case["case"]["tokens"]: case for case in report["cases"]}


def tail_costs(op, m, block):
    rows = tail_probes(op, m, block)
    out = {"instructions": {}, "kernel_ticks": {}}
    for key, field in (("instructions", "roi_instructions"), ("kernel_ticks", "kernel_ticks")):
        value = lambda n: rows[n][field]
        full = (value(16) - value(8)) / 8          # 满块里每个 token 的代价
        tail1 = value(9) - value(8)                # 加一个只有 1 个 token 的尾块
        tail3 = value(11) - value(8)               # 加一个有 3 个 token 的尾块
        out[key] = {"n8": value(8), "n9": value(9), "n11": value(11), "n16": value(16),
                    "full_token": full, "tail_block_1": tail1, "tail_block_3": tail3,
                    # 尾块开销：尾块比同样数量满块 token 多出的代价
                    "overhead_1": tail1 - full, "overhead_3": tail3 - 3 * full}
    return out


def make_traces(op, m, block):
    """用 evaluate.py 重跑四个用例并保留指令跟踪（标签 trace-b<B>，结果不计分）。"""
    from evaluate import evaluate
    path = RUNS / "_attribution" / f"trace_{op}_m{m}_b{block}.json"
    with contextlib.redirect_stdout(io.StringIO()):
        evaluate(op, m, block, candidate(op, m, block), f"trace-b{block}", out=path, only=list(CASES), keep_trace=True)


def group(op, m):
    result = {"operator": op, "mhc_mult": m, "cases": {}}
    for case in CASES:
        rows = {}
        for block in BLOCKS:
            run = RUNS / op / f"m{m}" / f"trace-b{block}" / case
            if not (run / "m5out" / "exec.log").is_file():
                make_traces(op, m, block)
            profile = pc_profile(run, op)
            rows[f"b{block}"] = {
                "instructions": sum(i["count"] for i in profile.values()),
                "misaligned": sum(i["misaligned"] for i in profile.values()),
                "kernel_levels": levels(profile, op, CASES[case], block),
                "functions": functions(profile),
            }
            if case == "sixteen-tokens-multi-full":
                # 外层块层和其它层的指令清单：B=8 在这里多出的就是子块循环的控制代码。
                rows[f"b{block}"]["kernel_outer_instructions"] = listed(profile, op, CASES[case], block, ("outer", "irregular"))
            if case == "sixteen-tokens-multi-full" and block in MULTS:
                result[f"b{block}_sixteen_profile"] = profile
        result["cases"][case] = rows
    result["b8_vs_b4_sixteen"] = compare_bodies(result["b4_sixteen_profile"], result["b8_sixteen_profile"], op)
    for block in MULTS:
        del result[f"b{block}_sixteen_profile"]
    result["tail_probe"] = {f"b{block}": tail_costs(op, m, block) for block in BLOCKS}
    return result


def markdown(report):
    op, m = report["operator"], report["mhc_mult"]
    lines = [f"## `{op}` M={m}：指令流归因（N=16 满块多块，N=9 尾块）", ""]
    for case in ("sixteen-tokens-multi-full", "nine-tokens-tail-b8"):
        rows = report["cases"][case]
        lines += [f"### {case}", "",
                  "算子函数自己的指令按执行次数分层：固定（1 次）、每 token、每块（B=8 时是每子块）、每个外层块（仅 B=8）、其它。", "",
                  "| B | 指令数 | 跨界取指 | 固定 | 每 token | 每块（子块） | 外层块（仅 B=8） | 其它 | 算子函数 | normalize_axis | expf | 包装函数 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for block in BLOCKS:
            row = rows[f"b{block}"]
            lv = row["kernel_levels"]
            fn = row["functions"]
            lines.append(f"| {block} | {row['instructions']:,} | {row['misaligned']:,} | {lv['fixed']['dynamic']:,} | "
                         f"{lv['token']['dynamic']:,} | {lv['block']['dynamic']:,} | {lv['outer']['dynamic']:,} | "
                         f"{lv['irregular']['dynamic']:,} | "
                         f"{fn.get(op, {}).get('dynamic', 0):,} | {fn.get('normalize_axis', {}).get('dynamic', 0):,} | "
                         f"{fn.get('expf', {}).get('dynamic', 0):,} | {fn.get(f'_mlir_ciface_{op}', {}).get('dynamic', 0):,} |")
        lines.append("")
        if case == "sixteen-tokens-multi-full":
            for block in (4, 8):
                items = rows[f"b{block}"]["kernel_outer_instructions"]
                lines += [f"B={block} 在“外层块”和“其它”两层的指令（N=16，共 {sum(i['count'] for i in items):,} 条）：", ""]
                lines += [f"- `{item['text']}` × {item['count']}" for item in items]
                lines.append("")
    lines += ["### 尾块开销（探针：N = 8、9、11、16，其它参数相同；不属于冻结用例）", "",
              "满块 token 代价 = (I16 − I8) / 8；尾块代价 = I9 − I8（1 个 token 的尾块）和 I11 − I8（3 个 token 的尾块）；"
              "尾块开销 = 尾块代价 − 同样数量满块 token 的代价。I 是指令数，T 是 kernel_ticks。", "",
              "| B | I8 | I9 | I11 | I16 | 满块 token (I) | 1-token 尾块 (I) | 3-token 尾块 (I) | 尾块开销 1 (I) | 尾块开销 3 (I) | 满块 token (T) | 1-token 尾块 (T) | 尾块开销 1 (T) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for block in BLOCKS:
        c = report["tail_probe"][f"b{block}"]
        i, k = c["instructions"], c["kernel_ticks"]
        lines.append(f"| {block} | {i['n8']:,} | {i['n9']:,} | {i['n11']:,} | {i['n16']:,} | {i['full_token']:,.0f} | "
                     f"{i['tail_block_1']:,} | {i['tail_block_3']:,} | {i['overhead_1']:+,.0f} | {i['overhead_3']:+,.0f} | "
                     f"{k['full_token']:,.0f} | {k['tail_block_1']:,} | {k['overhead_1']:+,.0f} |")
    lines.append("")
    cmp = report["b8_vs_b4_sixteen"]
    lines += ["### B=8 与 B=4 的块体对比（N=16）", "",
              f"- 块体静态指令数：B=4 {cmp['body_static_b4']}，B=8 {cmp['body_static_b8']}；块体动态指令数：B=4 {cmp['body_dynamic_b4']:,}，B=8 {cmp['body_dynamic_b8']:,}。",
              f"- 块体动态轮廓（每条指令的执行次数）完全相同：{cmp['dynamic_profile_identical']}。",
              f"- 只出现在一边的（指令，执行次数）：B=4 独有 {len(cmp['only_in_b4'])} 项，B=8 独有 {len(cmp['only_in_b8'])} 项。",
              f"- 块体静态序列相似度：带操作数 {cmp['text_sequence_similarity']:.1%}，只看助记符 {cmp['mnemonic_sequence_similarity']:.1%}。", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for op in OPERATORS:
        for m in MULTS:
            report = group(op, m)
            write_json(OUT / f"{op}_m{m}.json", report)
            text = markdown(report)
            (OUT / f"{op}_m{m}.md").write_text(text + "\n")
            parts.append(text)
            cmp = report["b8_vs_b4_sixteen"]
            print(f"{op} m{m}: N=16 kernel body identical dynamic profile: {cmp['dynamic_profile_identical']} "
                  f"(only B=4: {len(cmp['only_in_b4'])}, only B=8: {len(cmp['only_in_b8'])}); "
                  f"text similarity {cmp['text_sequence_similarity']:.1%}, mnemonic {cmp['mnemonic_sequence_similarity']:.1%}")
    (OUT / "SUMMARY.md").write_text("# 指令流归因\n\n" + "\n".join(parts))


if __name__ == "__main__":
    main()
