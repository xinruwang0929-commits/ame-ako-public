"""由评测 JSON 和归因 JSON 生成 results/REPORT.md 的全部表格和结论数字。数字不手抄。

排名规则（见 REPORT.md）：
  - 只有全部用例通过的候选参加排名；官方指标是合计 kernel_ticks。
  - 两个候选比较时，同时看三种数：实测合计 ticks、算子代码整体平移 2 字节后的合计 ticks、指令数。
    三者同号，并且逐用例指令数同向（13 组里没有反向），才说“更快”或“更慢”，并给出两种对齐下的差距范围；
    否则记为“噪声内并列”。

用法：python -B summarize.py
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, read_json

BLOCKS = (1, 2, 4, 8)
GROUPS = [(op, m) for op in ("pre_split_mixes", "pre_big_fuse") for m in (4, 8)]
NAME = {"pre_split_mixes": "`pre_split_mixes`", "pre_big_fuse": "`pre_big_fuse`"}
FULL = "sixteen-tokens-multi-full"
SMALL = ("single-token", "two-tokens", "three-tokens-tail-b2", "three-tokens-tail-b4")


def load(op, m):
    return {block: read_json(RESULTS / op / f"m{m}" / f"b{block}.json") for block in BLOCKS}


def total(report, key):
    return sum(case[key] for case in report["cases"])


def pct(new, old):
    return (new - old) / old * 100


def fmt(value):
    return f"{value:,}"


def sci(value):
    """3.73e-9 这样的写法。"""
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def group_data(op, m):
    reports = load(op, m)
    rows = {}
    for block, report in reports.items():
        assert report["passed"] and report["scored"], f"{op} m{m} b{block} is not an all-pass scored candidate"
        rows[block] = {
            "ticks": report["kernel_ticks_total"], "instructions": total(report, "roi_instructions"),
            "misaligned": total(report, "misaligned_fetches"), "shift2": total(report, "kernel_ticks_shift2"),
            "cases": {case["case"]["id"]: case for case in report["cases"]},
        }
    order = sorted(BLOCKS, key=lambda block: rows[block]["ticks"])
    return {"op": op, "m": m, "rows": rows, "order": order, "best": order[0], "ids": list(rows[1]["cases"])}


def compare(data, a, b):
    """候选 a 相对 b：三种合计差、逐用例方向。"""
    ra, rb = data["rows"][a], data["rows"][b]
    delta = ra["instructions"] - rb["instructions"]
    per_case = [ra["cases"][cid]["roi_instructions"] - rb["cases"][cid]["roi_instructions"] for cid in data["ids"]]
    per_case_ticks = [ra["cases"][cid]["kernel_ticks"] - rb["cases"][cid]["kernel_ticks"] for cid in data["ids"]]
    signs = {pct(ra["ticks"], rb["ticks"]) > 0, pct(ra["shift2"], rb["shift2"]) > 0, delta > 0}
    same = sum(1 for value in per_case if (value <= 0 if delta <= 0 else value >= 0))
    decided = len(signs) == 1 and same == len(per_case)
    low, high = sorted((abs(pct(ra["ticks"], rb["ticks"])), abs(pct(ra["shift2"], rb["shift2"]))))
    return {"a": a, "b": b, "decided": decided, "faster": decided and ra["ticks"] < rb["ticks"], "range": (low, high),
            "ticks_pct": pct(ra["ticks"], rb["ticks"]), "instructions_pct": pct(ra["instructions"], rb["instructions"]),
            "cases_same_direction": same, "cases_faster_by_ticks": sum(1 for value in per_case_ticks if value < 0)}


def verdict(cmp):
    if not cmp["decided"]:
        return "噪声内并列"
    low, high = cmp["range"]
    if abs(high - low) < 0.005:
        return f"{'更快' if cmp['faster'] else '更慢'} {high:.2f}%"
    return f"{'更快' if cmp['faster'] else '更慢'} {low:.2f}%–{high:.2f}%（两种对齐下）"


def structure(tokens, block):
    full, tail = divmod(tokens, block)
    return f"{full} 满块" + (f" + 尾块 {tail}" if tail else "")


def size_class(tokens):
    return {1: "单 token", 2: "单尾块", 3: "单尾块", 4: "单满块（B=4）/ 单尾块（B=8）",
            8: "单满块（B=8）/ 两满块（B=4）", 16: "多块，无尾块"}.get(tokens, "多块 + 尾块")


def ranking_table(data):
    base = data["rows"][1]
    lines = ["| B | 合计 kernel_ticks | 相对本组 B=1 | 指令数 | 相对 B=1 | 跨界取指 | 平移 2 字节后的合计 | 两种对齐的平均 |",
             "|---|---|---|---|---|---|---|---|"]
    for block in BLOCKS:
        row = data["rows"][block]
        mark = " **（本组已测候选中最快）**" if block == data["best"] else ""
        lines.append(f"| {block}{mark} | {fmt(row['ticks'])} | {pct(row['ticks'], base['ticks']):+.2f}% | {fmt(row['instructions'])} | "
                     f"{pct(row['instructions'], base['instructions']):+.2f}% | {fmt(row['misaligned'])} | {fmt(row['shift2'])} | "
                     f"{fmt((row['ticks'] + row['shift2']) // 2)} |")
    return "\n".join(lines)


def per_case_table(data):
    lines = ["| 用例 | N | B=1 | B=2 | B=4 | B=8 |", "|---|---|---|---|---|---|"]
    for cid in data["ids"]:
        tokens = data["rows"][1]["cases"][cid]["case"]["tokens"]
        cells = [data["rows"][block]["cases"][cid]["kernel_ticks"] for block in BLOCKS]
        best = min(cells)
        lines.append(f"| {cid} | {tokens} | " + " | ".join(f"**{fmt(cell)}**" if cell == best else fmt(cell) for cell in cells) + " |")
    return "\n".join(lines)


def b8_vs_b4_table(data):
    lines = ["| 用例 | N | B=4 | B=8 | B=8 − B=4 | 百分比 | 指令数 B=4 | 指令数 B=8 | 指令数差 |", "|---|---|---|---|---|---|---|---|---|"]
    for cid in data["ids"]:
        four, eight = data["rows"][4]["cases"][cid], data["rows"][8]["cases"][cid]
        lines.append(f"| {cid} | {four['case']['tokens']} | {fmt(four['kernel_ticks'])} | {fmt(eight['kernel_ticks'])} | "
                     f"{eight['kernel_ticks'] - four['kernel_ticks']:+,} | {pct(eight['kernel_ticks'], four['kernel_ticks']):+.2f}% | "
                     f"{fmt(four['roi_instructions'])} | {fmt(eight['roi_instructions'])} | {eight['roi_instructions'] - four['roi_instructions']:+,} |")
    four, eight = data["rows"][4], data["rows"][8]
    lines.append(f"| **合计** | {sum(data['rows'][1]['cases'][c]['case']['tokens'] for c in data['ids'])} | {fmt(four['ticks'])} | "
                 f"{fmt(eight['ticks'])} | {eight['ticks'] - four['ticks']:+,} | {pct(eight['ticks'], four['ticks']):+.2f}% | "
                 f"{fmt(four['instructions'])} | {fmt(eight['instructions'])} | {eight['instructions'] - four['instructions']:+,} |")
    return "\n".join(lines)


def winners_table(data):
    lines = ["| 用例 | N | 规模类别 | 块结构 B=2 / B=4 / B=8 | 最快 B（ticks） | 与第二名之差 | 四个 B 的 ticks 极差 | "
             "指令数最少的 B | 四个 B 的指令数极差 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cid in data["ids"]:
        tokens = data["rows"][1]["cases"][cid]["case"]["tokens"]
        ticks = sorted((data["rows"][block]["cases"][cid]["kernel_ticks"], block) for block in BLOCKS)
        instrs = sorted((data["rows"][block]["cases"][cid]["roi_instructions"], block) for block in BLOCKS)
        lines.append(f"| {cid} | {tokens} | {size_class(tokens)} | {' / '.join(structure(tokens, block) for block in (2, 4, 8))} | "
                     f"B={ticks[0][1]} | {pct(ticks[1][0], ticks[0][0]):.2f}% | {pct(ticks[-1][0], ticks[0][0]):.2f}% | "
                     f"B={instrs[0][1]} | {pct(instrs[-1][0], instrs[0][0]):.2f}% |")
    return "\n".join(lines)


def spans(data):
    """单个用例里四个 B 的最大相对差（ticks 和指令数）。"""
    tick = max(pct(max(data["rows"][b]["cases"][cid]["kernel_ticks"] for b in BLOCKS),
                   min(data["rows"][b]["cases"][cid]["kernel_ticks"] for b in BLOCKS)) for cid in data["ids"])
    instr = max(pct(max(data["rows"][b]["cases"][cid]["roi_instructions"] for b in BLOCKS),
                    min(data["rows"][b]["cases"][cid]["roi_instructions"] for b in BLOCKS)) for cid in data["ids"])
    return tick, instr


def composition_table(attr, op):
    lines = ["| B | 指令数 | 跨界取指 | 算子函数 | 其中固定 | 每 token | 每块（子块） | 外层块（仅 B=8） | 其它 | 与分块无关的部分 | 占比 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    shares = []
    for block in BLOCKS:
        row = attr["cases"][FULL][f"b{block}"]
        lv, fn = row["kernel_levels"], row["functions"]
        kernel = fn.get(op, {}).get("dynamic", 0)
        rest = row["instructions"] - kernel
        shares.append(rest / row["instructions"] * 100)
        lines.append(f"| {block} | {fmt(row['instructions'])} | {fmt(row['misaligned'])} | {fmt(kernel)} | {lv['fixed']['dynamic']} | "
                     f"{fmt(lv['token']['dynamic'])} | {fmt(lv['block']['dynamic'])} | {lv['outer']['dynamic']} | {lv['irregular']['dynamic']} | "
                     f"{fmt(rest)} | {rest / row['instructions'] * 100:.1f}% |")
    return "\n".join(lines), shares


def tail_table(attr):
    lines = ["| B | 满块 token (I) | 1-token 尾块 (I) | 3-token 尾块 (I) | 尾块开销 1 (I) | 尾块开销 3 (I) |", "|---|---|---|---|---|---|"]
    for block in BLOCKS:
        i = attr["tail_probe"][f"b{block}"]["instructions"]
        lines.append(f"| {block} | {i['full_token']:,.0f} | {i['tail_block_1']:,} | {i['tail_block_3']:,} | "
                     f"{i['overhead_1']:+,.0f} | {i['overhead_3']:+,.0f} |")
    return "\n".join(lines)


def kernel_delta(attr, block, op):
    """N=16 时算子函数自己的动态指令数。"""
    return attr["cases"][FULL][f"b{block}"]["functions"].get(op, {}).get("dynamic", 0)


def winner_summary(d, metric="kernel_ticks"):
    """各规模赢家：组里按指定指标赢得最多的是哪个 B，哪些用例例外。"""
    wins = {cid: min(BLOCKS, key=lambda b: d["rows"][b]["cases"][cid][metric]) for cid in d["ids"]}
    modal = max(BLOCKS, key=lambda b: sum(1 for w in wins.values() if w == b))
    count = sum(1 for w in wins.values() if w == modal)
    return modal, count, [(cid, w) for cid, w in wins.items() if w != modal]


def main():
    data = {(op, m): group_data(op, m) for op, m in GROUPS}
    attrs = {(op, m): read_json(RESULTS / "attribution" / f"{op}_m{m}.json") for op, m in GROUPS}
    out = [data[group] for group in GROUPS]
    verdicts = {group: compare(data[group], 8, 4) for group in GROUPS}

    # ---------- 1. 结论 ----------
    text = ["# REPORT — `mhc_mult` 是否影响最优 token 分块", "",
            "本报告的表格由 `scripts/summarize.py` 从 `results/` 下的评测 JSON 和归因 JSON 生成，结论里的数字也取自同一处；"
            "第 2 节的设置描述和第 9 节的限制是手写的。", "",
            "## 1. 结论", "",
            "| 算子 | M | 本组已测候选中最快的 B | 合计 kernel_ticks | 相对本组 B=1 | 第二名 | 领先第二名 | 差距是否成立 |",
            "|---|---|---|---|---|---|---|---|"]
    for d in out:
        best, second = d["best"], d["order"][1]
        cmp = compare(d, best, second)
        text.append(f"| {NAME[d['op']]} | {d['m']} | B={best} | {fmt(d['rows'][best]['ticks'])} | "
                    f"{pct(d['rows'][best]['ticks'], d['rows'][1]['ticks']):+.2f}% | B={second} | "
                    f"{cmp['range'][0]:.2f}%–{cmp['range'][1]:.2f}% | {'成立' if cmp['decided'] else '不成立，噪声内并列'} |")
    text += ["", "三个问题的回答（依据见第 3–8 节）：", ""]
    for op in ("pre_split_mixes", "pre_big_fuse"):
        d4, d8 = data[(op, 4)], data[(op, 8)]
        text.append(f"- **合计最低的 B（{NAME[op]}）**：M=4 时是 B={d4['best']}，M=8 时是 B={d8['best']}"
                    + ("。" if d4["best"] == d8["best"] else "。两个名次之间的差距见下面两条和第 8 节。"))
    for group in GROUPS:
        text.append(f"- **M={group[1]} 时 B=8 相对 B=4 的收益（{NAME[group[0]]}）**：B=8 {verdict(verdicts[group])}。")
    def describe(d, metric):
        modal, count, others = winner_summary(d, metric)
        return (f"B={modal} 在 {count} 个上最低" + ("。" if not others else
                "；例外：" + "、".join(f"{cid} 是 B={w}" for cid, w in others) + "。"))

    for d in out:
        text.append(f"- **各输入规模的赢家（{NAME[d['op']]}，M={d['m']}）**：按 ticks，13 个用例里 {describe(d, 'kernel_ticks')}"
                    f"按指令数，{describe(d, 'roi_instructions')}")
    text += ["", "按输入规模归并：", ""]
    for op in ("pre_split_mixes", "pre_big_fuse"):
        for m in (4, 8):
            d = data[(op, m)]
            one = [d["rows"][b]["cases"]["single-token"]["roi_instructions"] for b in BLOCKS]
            rest = [cid for cid in d["ids"] if cid != "single-token"]
            lowest = lambda cid, metric: min(BLOCKS, key=lambda b: d["rows"][b]["cases"][cid][metric])
            ticks4 = sum(1 for cid in rest if lowest(cid, "kernel_ticks") == 4)
            instr4 = sum(1 for cid in rest if lowest(cid, "roi_instructions") == 4)
            text.append(f"- {NAME[op]}，M={m}：N=1 时四个 B 的指令数相差 {pct(max(one), min(one)):.2f}%，最少的是 B={BLOCKS[one.index(min(one))]}；"
                        f"N ≥ 2 的 12 个用例里，B=4 的 ticks 最低的有 {ticks4} 个，指令数最少的有 {instr4} 个。")
    text.append("")

    # ---------- 2. 设置 ----------
    cross = read_json(RESULTS / "reference_crosscheck.json")

    def worst(op, prefix):
        return max(value for row in cross[op] for key, value in row["max_abs_error"].items() if key.startswith(prefix))

    cross_ok = all(row["ok"] for rows in cross.values() for row in rows)
    big_host = worst("pre_big_fuse", "vs_host")
    text += ["## 2. 实验设置", "",
             "- 固定项：Buddy/LLVM 工具链、gem5 Atomic SE（`run-se.py` 只做旧脚本里的同一处 sed）、"
             "计时区间（C wrapper 入口到返回 `main` 后第一条指令）、FP32 物理 4×4 AME tile。",
             "- 16 个候选 = 2 个算子 × M ∈ {4, 8} × B ∈ {1, 2, 4, 8}。四个 B=1 基线由 Claude Code 做基线适配，"
             "十二个分块候选由 AKO4ALL 从本组 B=1 基线派生；组内只改 token 分块及其行映射、子块和尾块控制。",
             "- M=8 是按固定提交 `36d9e45d` 同一数学定义、取 `mhc_mult=8` 实例化的扩展实现；上游只保证和测试 M=4。见 `SEMANTICS.md`。",
             "- 每个算子、每个 M 各 13 组冻结用例（N = 1、2、3、4、5、7、8、9、11、13、14、16、17，共 110 个 token），"
             "M=4 与 M=8 配对，只改宽度。输入没有随机种子，全部由确定性公式生成。",
             "- 正确性：独立 CPU 参考 + MutaKernel。`pre_split_mixes` 沿用 `validate_pair`（FP32 rtol 1e-5 / atol 1e-6）；"
             "`pre_big_fuse` 沿用 `compare_outputs`（FP32 rtol 2e-6 / atol 2e-7），`layer_input` 按 BF16 原始位比较。"
             "16 个候选都是 13/13 通过，输出与参考逐位相同。",
             f"- 独立 CPU 参考的交叉核对（`results/reference_crosscheck.json`，{len(cross['pre_split_mixes']) + len(cross['pre_big_fuse'])} 行，"
             f"{'全部通过' if cross_ok else '有未通过的行'}）：对现有宿主参考，`pre_big_fuse` 在历史用例和本轮 M=4 用例上 "
             f"{'FP32 逐位相同' if big_host == 0 else f'最大绝对误差 {sci(big_host)}'}，`layer_input` 的 BF16 位相同；"
             f"`pre_split_mixes` 最大绝对误差 {sci(worst('pre_split_mixes', 'vs_host'))}。对历史复现跑出的内核输出，"
             f"两个参考都通过同样的 MutaKernel 判据。对用 torch 写的同定义参考（含 M=8），最大绝对误差 "
             f"{sci(worst('pre_split_mixes', 'vs_torch'))}（`pre_split_mixes`）和 {sci(worst('pre_big_fuse', 'vs_torch'))}（`pre_big_fuse`）。",
             "- 负对照 5 个都被判错：四个 4×4 各自归一化（仅 `pre_big_fuse`）、comb 左右列块写反（两个算子）、"
             "B=4 漏写尾块（两个算子）。见 `results/mutation/summary.json`。",
             "- 历史复现：两个 M=4 历史原始版用新流水线逐组复跑，18 组 ticks 与历史记录完全一致"
             "（222,512,000 和 698,211,000），记录在 `results/history/`，不参与本轮排名。", ""]

    # ---------- 3. 排名 ----------
    shifts = [abs(pct(d["rows"][b]["shift2"], d["rows"][b]["ticks"])) for d in out for b in BLOCKS]
    case_shifts = [abs(c["kernel_ticks_shift2"] - c["kernel_ticks"]) / max(c["kernel_ticks"], c["kernel_ticks_shift2"]) * 100
                   for d in out for b in BLOCKS for c in d["rows"][b]["cases"].values()]
    text += ["## 3. 排名（按算子 × M）", "",
             "四个组里所有候选都全部通过，所以四个 B 都参加排名。官方指标是合计 `kernel_ticks`。", "",
             "另外两列是诊断，不参与排名。“平移 2 字节后的合计”是把算子自己的代码整体平移 2 字节后会得到的 ticks："
             "原本对齐的 4 字节指令变成跨界取指，反之亦然。“两种对齐的平均”是两者的平均。"
             f"它们用来说明布局的影响：同一个候选平移 2 字节后，合计相差 {min(shifts):.2f}%–{max(shifts):.0f}%；"
             f"单个用例最大相差 {max(case_shifts):.0f}%。每个用例链接出的内核地址不同，所以逐用例的 ticks 不能直接跨用例比较。", ""]
    for d in out:
        text += [f"### {NAME[d['op']]}，M={d['m']}", "", ranking_table(d), ""]
    text += ["“差距是否成立”的判法：比较两个候选时同时看实测合计 ticks、平移 2 字节后的合计 ticks、指令数，"
             "三者同号且 13 组指令数没有反向，才算差距成立；否则记为噪声内并列。", ""]

    # ---------- 4. 逐组 ----------
    text += ["## 4. 逐组 ticks", "", "粗体是该用例里最快的 B。", ""]
    for d in out:
        text += [f"### {NAME[d['op']]}，M={d['m']}", "", per_case_table(d), ""]

    # ---------- 5. B=8 对 B=4 ----------
    text += ["## 5. B=8 对 B=4（单列）", "",
             "B=8 的八行分成两个四行子块，子块体与 B=4 候选的块体逐行相同（只多 4 个空格的缩进）。", ""]
    for d in out:
        cmp = verdicts[(d["op"], d["m"])]
        text += [f"### {NAME[d['op']]}，M={d['m']}", "",
                 f"B=8 相对 B=4：{verdict(cmp)}。逐用例指令数同向 {cmp['cases_same_direction']}/13；"
                 f"按 ticks，B=8 在 {cmp['cases_faster_by_ticks']} 个用例里更快。", "", b8_vs_b4_table(d), ""]

    # ---------- 6. 各规模赢家 ----------
    text += ["## 6. 各输入规模的赢家", "",
             "“与第二名之差”是 ticks 的相对差；“极差”是一个用例里四个 B 的最大值相对最小值的差。", ""]
    for d in out:
        tick, instr = spans(d)
        text += [f"### {NAME[d['op']]}，M={d['m']}", "",
                 f"单个用例里四个 B 的最大差：ticks {tick:.2f}%，指令数 {instr:.2f}%。", "", winners_table(d), ""]

    # ---------- 7. 归因 ----------
    text += ["## 7. 归因", "",
             "证据来自保留的指令跟踪（`scripts/trace_compare.py`，逐条清单在 `results/attribution/SUMMARY.md`）。", ""]
    for d in out:
        attr = attrs[(d["op"], d["m"])]
        table, shares = composition_table(attr, d["op"])
        body = attr["b8_vs_b4_sixteen"]
        lv4, lv8 = attr["cases"][FULL]["b4"]["kernel_levels"], attr["cases"][FULL]["b8"]["kernel_levels"]
        text += [f"### {NAME[d['op']]}，M={d['m']}", "",
                 "**指令构成（N=16，满块多块）**。“算子函数”是算子自己的代码，按每条指令的执行次数分层；"
                 "“与分块无关的部分”是不在算子函数里的指令（`expf`、`normalize_axis`、C 包装函数），它们只随 token 数变化。", "", table, "",
                 "**尾块开销**（探针：N = 8、9、11、16，其它参数相同，不属于冻结用例）。"
                 "满块 token 代价 = (I16 − I8) / 8；尾块代价 = I9 − I8 或 I11 − I8；"
                 "尾块开销 = 尾块代价 − 同样数量满块 token 的代价。I 是指令数。", "", tail_table(attr), "",
                 f"**B=8 与 B=4 的块体（N=16）**：两者的助记符序列相似度 {body['mnemonic_sequence_similarity']:.1%}"
                 f"（带操作数 {body['text_sequence_similarity']:.1%}）。每 token 层的指令数：B=4 {fmt(lv4['token']['dynamic'])}，"
                 f"B=8 {fmt(lv8['token']['dynamic'])}；每块（子块）层：B=4 {fmt(lv4['block']['dynamic'])}，"
                 f"B=8 {fmt(lv8['block']['dynamic'])}；B=8 另有外层块层 {lv8['outer']['dynamic']} 条、其它层 {lv8['irregular']['dynamic']} 条"
                 f"（B=4 的其它层 {lv4['irregular']['dynamic']} 条）。外层块层就是子块循环的控制代码。", ""]

    big_shares = [share for group in GROUPS if group[0] == "pre_big_fuse" for share in composition_table(attrs[group], group[0])[1]]
    big_span = (min(pct(d["rows"][b]["ticks"], d["rows"][1]["ticks"]) for d in out if d["op"] == "pre_big_fuse" for b in BLOCKS),
                max(pct(d["rows"][b]["ticks"], d["rows"][1]["ticks"]) for d in out if d["op"] == "pre_big_fuse" for b in BLOCKS))
    kernel_diff = {group: kernel_delta(attrs[group], 8, group[0]) - kernel_delta(attrs[group], 4, group[0]) for group in GROUPS}
    # 每 token 的 tile 操作数：每个 tile 操作对应一次 mss.rm。
    tile_ops = {group: [data[group]["rows"][b]["cases"][FULL]["tile_ops"].get("mss.rm", 0) / 16 for b in BLOCKS]
                for group in GROUPS}
    small_split = {}
    for g in GROUPS:
        if g[0] == "pre_split_mixes":
            for cid in SMALL:
                if cid in data[g]["rows"][1]["cases"]:
                    tokens = data[g]["rows"][1]["cases"][cid]["case"]["tokens"]
                    value = pct(data[g]["rows"][4]["cases"][cid]["roi_instructions"], data[g]["rows"][1]["cases"][cid]["roi_instructions"])
                    small_split[tokens] = min(small_split.get(tokens, 0.0), value)
    small_big = {g[1]: pct(data[g]["rows"][4]["cases"]["single-token"]["roi_instructions"], data[g]["rows"][1]["cases"]["single-token"]["roi_instructions"])
                 for g in GROUPS if g[0] == "pre_big_fuse"}
    gains = {g[1]: pct(data[g]["rows"][4]["ticks"], data[g]["rows"][1]["ticks"]) for g in GROUPS if g[0] == "pre_split_mixes"}
    big_m8_b2 = pct(data[("pre_big_fuse", 8)]["rows"][2]["instructions"], data[("pre_big_fuse", 8)]["rows"][1]["instructions"])
    big_m8_b4 = pct(data[("pre_big_fuse", 8)]["rows"][4]["instructions"], data[("pre_big_fuse", 8)]["rows"][1]["instructions"])
    tails = {group: [attrs[group]["tail_probe"][f"b{b}"]["instructions"]["tail_block_1"] for b in BLOCKS] for group in GROUPS}
    tail_span = max(pct(max(v), min(v)) for v in tails.values())
    tail_vs_b1 = max(abs(attrs[g]["tail_probe"][f"b{b}"]["instructions"]["tail_block_1"]
                         - attrs[g]["tail_probe"]["b1"]["instructions"]["full_token"])
                     / attrs[g]["tail_probe"]["b1"]["instructions"]["full_token"] * 100 for g in GROUPS for b in BLOCKS)
    # N=1 时 B=4 比 B=1 多出的指令落在哪一类。
    small_extra = {}
    for group in GROUPS:
        if group[0] != "pre_big_fuse":
            continue
        one = data[group]["rows"][1]["cases"]["single-token"]
        four = data[group]["rows"][4]["cases"]["single-token"]
        small_extra[group[1]] = {
            "int": four["classes"].get("scalar_int", 0) - one["classes"].get("scalar_int", 0),
            "control": four["classes"].get("control", 0) - one["classes"].get("control", 0),
            "fp": four["classes"].get("scalar_fp", 0) - one["classes"].get("scalar_fp", 0),
            "stack_load": four["memory"].get("stack_other_load", 0) - one["memory"].get("stack_other_load", 0),
        }
    cmp_big4 = verdicts[("pre_big_fuse", 4)]
    text += ["### 有证据的结论", "",
             f"1. **分块只影响算子函数自己的代码，被调函数不变。** 两个算子里 `expf` 和（`pre_big_fuse` 的）`normalize_axis` "
             f"的指令数在四个 B 下完全相同。`pre_big_fuse` 里这部分占 N=16 总指令数的 {min(big_shares):.0f}%–{max(big_shares):.0f}%，"
             f"所以分块最多只能动剩下的部分，实测合计相对 B=1 的变化在 {big_span[0]:+.2f}% 到 {big_span[1]:+.2f}% 之间。",
             f"2. **`pre_split_mixes` 的收益来自每个 tile 操作的固定开销被更多 token 摊薄。** 一个 tile 操作服务 B 个 token，"
             f"所以每 token 的 tile 操作数按 1/B 下降（N=16，M=4：{' → '.join(f'{v:g}' for v in tile_ops[('pre_split_mixes', 4)])}；"
             f"M=8：{' → '.join(f'{v:g}' for v in tile_ops[('pre_split_mixes', 8)])}），打包 scale/bias 和 tile 载入的指令数同步下降。"
             f"B=4 相对 B=1 的合计变化：M=4 {gains[4]:+.2f}%，M=8 {gains[8]:+.2f}%。M 越大可摊薄的越多，但最快的 B 不变。"
             f"`pre_big_fuse` 的 tile 操作数同样按 1/B 下降到 B=4 为止（M=4：{' → '.join(f'{v:g}' for v in tile_ops[('pre_big_fuse', 4)])}；"
             f"M=8：{' → '.join(f'{v:g}' for v in tile_ops[('pre_big_fuse', 8)])}），但 comb 的 tile 每个 token 各做一次，摊薄不了。",
             "3. **B=8 没有共享任何 tile 级的准备操作。** scale/bias 打包、AME 配置和种子拷贝在每个 tile 操作里各做一次，"
             f"B=8 和 B=4 的 tile 操作数相同（上一条的序列在 B=4 和 B=8 相等）。B=8 相对连续两次 B=4 只省了一次外层块循环控制，"
             f"却多了一层子块循环：N=16 时算子函数的指令数 B=8 比 B=4 "
             + "，".join(f"{NAME[g[0]]} M={g[1]} {kernel_diff[g]:+,.0f} 条" for g in GROUPS)
             + "。其中 `pre_big_fuse` M=4 的负值来自编译器寄存器分配的差别，见下面“仍然属于推测的部分”。",
             f"4. **尾块的代价接近一次完整的 tile 操作序列，与块里有几个 token 无关。** 一个只有 1 个 token 的尾块，"
             f"代价在各 B 下相差不到 {tail_span:.1f}%，并且与 B=1 时一个 token 的代价相差不到 {tail_vs_b1:.1f}%"
             "（表中“满块 token”一列 B=1 的值）；"
             f"而满块里一个 token 只占其中一部分，所以尾块开销是正的。"
             f"`pre_split_mixes` 在 N=1、2、3 时 B=4 的指令数都不高于 B=1（"
             + "，".join(f"N={n} 时最多省 {abs(v):.2f}%" for n, v in sorted(small_split.items())) + "），"
             f"小输入不需要为尾块退回小 B。`pre_big_fuse` 在 N=1 时 B=4 比 B=1 多 {abs(small_big[4]):.2f}%（M=4）和 {abs(small_big[8]):.2f}%（M=8），"
             f"多出的指令都在算子函数里（M=4：整数 {small_extra[4]['int']:+,} 条，栈读 {small_extra[4]['stack_load']:+,} 次；"
             f"M=8：整数 {small_extra[8]['int']:+,} 条，控制 {small_extra[8]['control']:+,} 条，栈读 {small_extra[8]['stack_load']:+,} 次）。"
             "它们对应按行保存 RMS、按行判断有效性的打包分支和更多的寄存器溢出；三者各占多少没有逐条拆分。",
             f"5. **ticks 的差距里有一部分是代码对齐。** 同一个候选把算子代码平移 2 字节，合计变化 {min(shifts):.2f}%–{max(shifts):.0f}%。"
             "第 1、3、5 节的“差距成立 / 噪声内并列”就是按这个判的。", "",
             "### 仍然属于推测的部分", "",
             f"- `pre_big_fuse` M=4 里 B=8 比 B=4 指令数少 {abs(cmp_big4['instructions_pct']):.2f}%，两种对齐下 ticks 快 "
             f"{cmp_big4['range'][0]:.2f}%–{cmp_big4['range'][1]:.2f}%。逐条对比看到：`pre_apply` 的内层循环（N=16 时每 token 64 次迭代）里，"
             "B=4 的代码每次迭代用两条指令重算 `pre` 缓冲区的地址，B=8 的代码把它放在被调用者保存的寄存器里，每次迭代只用一条加法。"
             "这是编译器在两层循环结构下寄存器分配的差别，不是 B=8 的结构性收益；同样的源码改法在 M=8 没有带来这个差别。"
             "换一个编译器版本或换一个函数形状，这个差别可能消失或反向，这一点没有做实验验证。",
             "- 把 scale/bias 打包提到子块循环之外（B=8 的两个子块共用一份）会不会让 B=8 追上或超过 B=4，本轮没有测："
             "这会改变基线的 scale/bias 复用策略，主实验不允许。", ""]

    # ---------- 8. 最后一张表 ----------
    all_cases = [case for d in out for block in BLOCKS for case in d["rows"][block]["cases"].values()]
    unmodeled = [case.get("unmodeled_ticks", 0) for case in all_cases]
    share = [case["unmodeled_ticks"] / case["kernel_ticks"] * 100 for case in all_cases if case.get("unmodeled_ticks")]
    max_share = max(share) if share else 0.0
    text += ["## 8. 最后一张表", "", "| 问题 | `pre_split_mixes` | `pre_big_fuse` |", "|---|---|---|"]
    split_change = data[("pre_split_mixes", 4)]["best"] != data[("pre_split_mixes", 8)]["best"]
    big_change = data[("pre_big_fuse", 4)]["best"] != data[("pre_big_fuse", 8)]["best"]
    s4, s8 = verdicts[("pre_split_mixes", 4)], verdicts[("pre_split_mixes", 8)]
    b4, b8 = verdicts[("pre_big_fuse", 4)], verdicts[("pre_big_fuse", 8)]
    s_best = data[("pre_split_mixes", 4)]["best"]
    split_change_text = "改变" if split_change else f"不改变：M=4 和 M=8 都是 B={s_best}"
    big_change_text = (f"名义上从 B={data[('pre_big_fuse', 4)]['best']} 变为 B={data[('pre_big_fuse', 8)]['best']}。"
                       f"M=4 时 B=8 对 B=4 {verdict(b4)}，差距成立但来源是编译器寄存器分配（第 7 节）；"
                       f"M=8 时 {verdict(b8)}。没有证据表明最优 B 随 M 改变") if big_change else "不改变"
    text += [f"| M 从 4 改到 8，最快的 B 是否改变 | {split_change_text} | {big_change_text} |",
             f"| 实验是否支持 `B = mhc_mult` | M=4 时 B=4 最快（B=4 对 B=8："
             f"{'更快' if s4['decided'] and not s4['faster'] else '更慢' if s4['decided'] else '并列'}"
             f" {s4['range'][0]:.2f}%–{s4['range'][1]:.2f}%）；M=8 时 B=8 对 B=4 {verdict(s8)}。"
             f"**不支持**：最快的 B 在两个 M 下都是 {s_best}，等于 tile 的行数，与 M 无关 | "
             f"M=4 时 B=8 的合计最低（B=8 对 B=4：{verdict(b4)}）；M=8 时 B=8 对 B=4 {verdict(b8)}。"
             "**不支持**：各 B 之间的差在噪声量级，看不出与 M 有关的规律 |",
             "| 哪些信息应进入分块选择规则 | (1) 物理 tile 的行数 4 是上限：超过它就要拆子块，子块之间不共享准备操作时，"
             "B=8 只比 B=4 多一层循环。(2) 可摊薄的部分占多少：pre/post 的列组数是 2·ceil(M/4)，每个列组一次 tile 操作；"
             f"M 越大收益越大（B=4 对 B=1：M=4 {gains[4]:+.1f}%，M=8 {gains[8]:+.1f}%），但最优 B 不变。(3) 尾块代价与块内 token 数无关，"
             "小输入不必退回小 B | "
             f"(1) 每个 token 的 Sinkhorn 和 sigmoid 是标量代码，与分块无关，占 {min(big_shares):.0f}%–{max(big_shares):.0f}%；"
             "分块对这个算子的作用上限只有几个百分点。(2) comb 每个 token 仍是自己的 M×M 矩阵，只有 pre/post 能按 token 摊薄。"
             f"(3) M=8 时 B=2 的指令数比 B=1 多 {abs(big_m8_b2):.2f}%，B=4 才回到 {big_m8_b4:+.2f}%："
             "按 token 摊薄的净效果是负的，推断是按行判断有效性的打包分支比省下的 tile 操作更贵（没有逐条拆分）；规则里要算净效果 |",
             "", "## 9. 适用范围和限制", "",
             "- 结论适用于：4×4 FP32 AME tile、本仓库固定的 Buddy/LLVM 工具链、gem5 Atomic SE 配置和计时区间、"
             "历史原始算法（每个 tile 单独打包 scale/bias，标量 `expf` 和标量 Sinkhorn）。",
             "- 内核是 RISC-V/AME 目标码，在 gem5 里仿真；GPU 侧的剖析工具（如 ncu）不适用，profile 来源是指令流和反汇编。",
             f"- 合计 ticks 受代码对齐影响：同一候选平移 2 字节后合计变化 {min(shifts):.2f}%–{max(shifts):.0f}%，"
             "单个用例可达两成。跨候选比较时同时给出了平移 2 字节后的合计和指令数。",
             f"- 取指时间模型（每条指令 1000 ticks，跨界取指再加 1000）在 16 个候选的 {len(all_cases)} 条用例记录里有 "
             f"{sum(1 for value in unmodeled if value)} 条对不上，差 {min(v for v in unmodeled if v):,} 或 {max(unmodeled):,} ticks。"
             "对不上的都是同一条 `sw`：保留的 64 份指令跟踪里，它是整个仿真中第一条访问某个 4 KiB 栈页的指令，"
             "同一个指令之后再执行就正常了。栈帧比基线大的 `pre_big_fuse` 内核才会碰到。"
             f"多出的 ticks 最多占该用例的 {max_share:.4f}%，不影响任何结论。推断是首次触页后的重试，没有查 gem5 源码确认。",
             "- 尾块开销用的是探针用例（不在冻结用例里），只用于归因，不参与排名。",
             "- 固定提交的完整文件树没能列出（`api.github.com` 从本机访问失败），M=8 的上游证据限于取回的 11 个文件。",
             "- 本报告只覆盖历史原始算法。上一轮那种 tile 化 Sinkhorn 和指数的实现里，分块占比会不同，结论不能直接搬用。",
             "- B=8 只测了一种写法：子块循环包住与 B=4 相同的块体，准备操作不提到子块循环之外。"
             "其它写法（例如两个子块共用 scale/bias tile）的结果可能不同。",
             ""]
    (RESULTS / "REPORT.md").write_text("\n".join(text))

    log = RESULTS / "ITERATIONS.md"
    if "## Summary" not in log.read_text():
        lines = ["", "## Summary", "", "由 `scripts/summarize.py` 生成。完整表格和归因见 `REPORT.md`。", "",
                 "| 算子 | M | B=1 | B=2 | B=4 | B=8 | 本组已测候选中最快 |", "|---|---|---|---|---|---|---|"]
        for d in out:
            lines.append(f"| {d['op']} | {d['m']} | " + " | ".join(fmt(d['rows'][b]['ticks']) for b in BLOCKS)
                         + f" | B={d['best']} |")
        with log.open("a") as stream:
            stream.write("\n".join(lines) + "\n")
    print(f"wrote {RESULTS / 'REPORT.md'}")


if __name__ == "__main__":
    main()
