"""AKO4ALL 的派生工具：从手写的 B=4 候选机械派生 B=2 和 B=8，保证组内只改 token 分块。

pre_split_mixes：B=1 基线里 tile 的行本来就对应 token（B=1 时只有第 0 行有效），
    所以 B=4 只是把块大小从 1 改成 4；B=2、B=8 再从 B=4 派生。
pre_big_fuse：B=4 候选由 AKO 手写（m4/candidates/pre_big_fuse.m4.b4.mlir 等），B=2、B=8 从它派生。

派生规则：
  B=2  = B=4 把“每块的 token 数”常量从 4 改成 2，其余逐字节相同（文件头的说明除外）。
  B=8  = B=4 的块体原样放进一个子块循环：每块 8 个 token，子块数 = ceil(有效行数 / 4)，
         每个子块最多 4 行。子块体与 B=4 的块体逐行相同，只多 4 个空格的缩进。
         块体之外只增加子块循环的控制代码，不把任何准备操作提到子块循环之外。

用法：
  python -B derive_blocks.py --operator pre_split_mixes --m 4
  python -B derive_blocks.py --operator pre_big_fuse --m 8
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OPERATORS

BLOCK4 = re.compile(r"(?m)^    %block = arith\.constant 4 : index$")
LOOP = re.compile(
    r"(?m)^      scf\.for %start = %c0 to %(\w+) step %block \{\n"
    r"        %left = arith\.subi %\1, %start : index\n"
    r"        %valid = arith\.minui %left, %block : index\n"
    r"(        // ---- 块体开始[^\n]*\n)")
END = re.compile(r"(?m)^        // ---- 块体结束 ----\n(?=      \}\n)")


def split_header(text):
    """把文件分成（头部的 // 注释行, 其余部分）。"""
    lines = text.splitlines(keepends=True)
    index = 0
    while index < len(lines) and lines[index].startswith("//"):
        index += 1
    return lines[:index], "".join(lines[index:])


def derive_b2(b4, block_note):
    header, rest = split_header(b4)
    assert len(BLOCK4.findall(rest)) == 1
    rest = BLOCK4.sub("    %block = arith.constant 2 : index", rest)
    header = [line.replace("// 父版本：", "// B=4 候选的父版本：") for line in header
              if not line.startswith(("// 本轮实验的", "// 只改 token 分块"))]
    head = ["// 本轮实验的 B=2 候选，由 AKO4ALL 用 scripts/derive_blocks.py 从本组的 B=4 候选派生。\n",
            block_note,
            "// 除“每块的 token 数”常量从 4 改成 2 和本文件头部的说明外，与 B=4 候选逐字节相同。\n"]
    return "".join(head + header) + rest


def derive_b8(b4, block_note, has_c3):
    header, rest = split_header(b4)
    match = LOOP.search(rest)
    assert match, "block loop header not found"
    end = END.search(rest)
    assert end, "block body end marker not found"
    body = rest[match.end():end.start()]
    assert "// ---- 块体" not in body, "nested body markers"
    target = match[1]
    closing = "      }\n"
    tail = rest[end.end():]
    assert tail.startswith(closing), "block loop does not close right after the body"
    wrapper = (
        "      // 每块处理 8 个 token，分成两个最多 4 行的子块；最后一块可能只剩 1 到 7 个。\n"
        "      scf.for %t0 = %c0 to %" + target + " step %block {\n"
        "        %left = arith.subi %" + target + ", %t0 : index\n"
        "        %valid8 = arith.minui %left, %block : index\n"
        "        // 子块数 = ceil(有效行数 / 4)。每个子块最多 4 行，子块体与 B=4 候选的块体逐行相同。\n"
        "        %sub_rounded = arith.addi %valid8, %c3 : index\n"
        "        %sub_count = arith.divui %sub_rounded, %c4 : index\n"
        "        scf.for %sub_i = %c0 to %sub_count step %c1 {\n"
        "          %sub_rows = arith.muli %sub_i, %c4 : index\n"
        "          %start = arith.addi %t0, %sub_rows : index\n"
        "          %sub_left = arith.subi %valid8, %sub_rows : index\n"
        "          %valid = arith.minui %sub_left, %c4 : index\n"
        "          // ---- 子块体开始（与 B=4 候选的块体相同）----\n"
    )
    indented = "".join(("    " + line) if line.strip() else line for line in body.splitlines(keepends=True))
    footer = (
        "          // ---- 子块体结束 ----\n"
        "        }\n"
    )
    rest = rest[:match.start()] + wrapper + indented + footer + tail
    if not has_c3:
        assert rest.count("    %block = arith.constant 4 : index\n") == 1
        rest = rest.replace("    %block = arith.constant 4 : index\n",
                            "    %block = arith.constant 8 : index\n    %c3 = arith.constant 3 : index\n")
    else:
        assert len(BLOCK4.findall(rest)) == 1
        rest = BLOCK4.sub("    %block = arith.constant 8 : index", rest)
    header = [line.replace("// 父版本：", "// B=4 候选的父版本：") for line in header
              if not line.startswith(("// 本轮实验的", "// 只改 token 分块"))]
    head = ["// 本轮实验的 B=8 候选，由 AKO4ALL 用 scripts/derive_blocks.py 从本组的 B=4 候选派生。\n",
            block_note,
            "// 块体之外只增加了子块循环的控制代码，没有把任何准备操作提到子块循环之外；\n"
            "// 子块体与 B=4 候选的块体逐行相同，只多 4 个空格的缩进。\n"]
    return "".join(head + header) + rest


def dedent4(text):
    return "".join(line[4:] if line.startswith("    ") else line for line in text.splitlines(keepends=True))


def body_of(text):
    """取出块体（B=4）或子块体（B=8）的文本，去掉一层 4 个空格的缩进。"""
    start = re.search(r"(?m)^ *// ---- (?:块体|子块体)开始[^\n]*\n", text)
    end = re.search(r"(?m)^ *// ---- (?:块体|子块体)结束 ----\n", text)
    lines = text[start.end():end.start()].splitlines(keepends=True)
    return "".join(lines)


def derive_split(m):
    root = OPERATORS / "pre_split_mixes"
    base = root / f"m{m}" / "baseline" / f"pre_split_mixes.m{m}.b1.mlir"
    text = base.read_text()
    old_loop = ("      // 每次处理一个 token：tile 只用第 0 行，其余三行填零。\n"
                "      scf.for %start = %c0 to %n step %c1 {\n"
                "        %remaining = arith.subi %n, %start : index\n"
                "        %valid = arith.minui %remaining, %c1 : index\n")
    new_loop = ("      // 每次处理最多 %block 个 token：tile 的第 r 行是块内第 r 个 token。\n"
                "      // 超出 valid 的行填零，不读输入也不写输出。\n"
                "      scf.for %start = %c0 to %n step %block {\n"
                "        %left = arith.subi %n, %start : index\n"
                "        %valid = arith.minui %left, %block : index\n"
                "        // ---- 块体开始（B=8 候选的子块体与这一段相同）----\n")
    close = "      }\n      // 完成所有块后释放 AME 并返回成功。"
    constants = "    // 浮点常量分别用于填零、sigmoid 的分子和分母、post 系数及 pre 的 epsilon。\n"
    assert text.count(old_loop) == 1 and text.count(close) == 1 and text.count(constants) == 1
    text = text.replace(old_loop, new_loop)
    text = text.replace(close, "        // ---- 块体结束 ----\n" + close)
    text = text.replace(constants, "    // 每块的 token 数。\n    %block = arith.constant 4 : index\n" + constants)
    header, rest = split_header(text)
    parent = f"m{m}/baseline/pre_split_mixes.m{m}.b1.mlir"
    keep = ("// Handwritten", "// Matrix arithmetic", "// 对应 TileLang", "// 它本身来自历史原始版",
            "// pre、post 各从", "// M=8 的语义依据", "// 上游只保证", "// 输入", "// !tile")
    header = [line.replace("每块 1 个 token", "token 分块见下") for line in header if line.startswith(keep)]
    header = [
        "// 本轮实验的 M=%d B=4 候选，由 AKO4ALL 用 scripts/derive_blocks.py 从本组的 B=1 基线派生。\n" % m,
        "// 父版本：%s（本组 B=1 基线）。\n" % parent,
        "// 只改 token 分块及其尾块控制：每块最多 4 个 token，最后一块可能只剩 1、2 或 3 个。\n"
        "// B=1 基线里 tile 的行本来就对应 token（B=1 时只有第 0 行有效），所以这里只把块大小从 1 改成 4：\n"
        "// 有效行读取输入并写出结果，超出 valid 的行填零、不读输入也不写输出。\n"
        "// 没有改：scale/bias 复用策略（每个 tile 单独打包）、指数和倒数算法（expf 和除法）、\n"
        "// 直接访存策略（无）、列下标和输出列的计算。\n",
    ] + header
    b4 = "".join(header) + rest
    note = ("// 父版本：m%d/candidates/pre_split_mixes.m%d.b4.mlir（本组 B=4 候选，它来自 B=1 基线）。\n" % (m, m)
            + "// 只改 token 分块：每块最多 %d 个 token。\n")
    b2 = derive_b2(b4, note % 2)
    b8 = derive_b8(b4, note % 8, has_c3=False)
    out = root / f"m{m}" / "candidates"
    targets = {2: (out / f"pre_split_mixes.m{m}.b2.mlir", b2),
               4: (out / f"pre_split_mixes.m{m}.b4.mlir", b4),
               8: (out / f"pre_split_mixes.m{m}.b8.mlir", b8)}
    return base, targets


def derive_big(m):
    root = OPERATORS / "pre_big_fuse"
    base = root / f"m{m}" / "candidates" / f"pre_big_fuse.m{m}.b4.mlir"
    b4 = base.read_text()
    note = ("// 父版本：m%d/candidates/pre_big_fuse.m%d.b4.mlir（本组 B=4 候选，它来自 B=1 基线）。\n" % (m, m)
            + "// 只改 token 分块：每块最多 %d 个 token。\n")
    b2 = derive_b2(b4, note % 2)
    b8 = derive_b8(b4, note % 8, has_c3=True)
    out = root / f"m{m}" / "candidates"
    targets = {2: (out / f"pre_big_fuse.m{m}.b2.mlir", b2),
               8: (out / f"pre_big_fuse.m{m}.b8.mlir", b8)}
    return base, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--operator", choices=("pre_split_mixes", "pre_big_fuse"), required=True)
    parser.add_argument("--m", type=int, choices=(4, 8), required=True)
    args = parser.parse_args()
    base, targets = (derive_split if args.operator == "pre_split_mixes" else derive_big)(args.m)
    for path, text in targets.values():
        path.write_text(text)
        print(f"wrote {path} ({len(text.splitlines())} lines)")
    b4 = targets[4][1] if 4 in targets else base.read_text()
    for block, (path, text) in targets.items():
        if block == 8:
            same = dedent4(body_of(text)) == body_of(b4)
            print(f"  B=8 sub-block body identical to B=4 body (ignoring 4-space indent): {same}")
        if block == 2:
            strip = lambda t: split_header(t)[1].replace("    %block = arith.constant 2 : index", "    %block = arith.constant 4 : index")
            print(f"  B=2 equals B=4 except the block constant and header: {strip(text) == split_header(b4)[1]}")


if __name__ == "__main__":
    main()
