"""生成负对照：在本实验的基线或候选上故意引入一处错误，用来验证评测能把它判错。

每个负对照都由一次精确的文本替换得到（替换前断言原文恰好出现一次），
同时写出与来源文件的 unified diff。负对照不参与排名。

  big_fuse-m8-tile-sinkhorn      仅 pre_big_fuse：M=8 的 comb 按四个 4×4 象限各自做 softmax 和 Sinkhorn
  split-m8-swap-comb-halves      pre_split_mixes：M=8 的 comb 左右两个列块写反
  big_fuse-m8-swap-comb-halves   pre_big_fuse：M=8 的 comb 左右两个列块写反
  split-m8-b4-drop-tail          pre_split_mixes：B=4 只处理完整的块，漏写尾块
  big_fuse-m8-b4-drop-tail       pre_big_fuse：B=4 只处理完整的块，漏写尾块

用法：python -B make_mutants.py
"""
from __future__ import annotations

import difflib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, OPERATORS

OUT = EXP / "mutation"


def once(text, old, new):
    assert text.count(old) == 1, f"expected exactly one occurrence: {old[:60]!r} (found {text.count(old)})"
    return text.replace(old, new)


def mark(text, line):
    return "// 【负对照：故意写错的实现，不参与排名】" + line + "\n" + text


def write(name, source, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.mlir").write_text(text)
    diff = difflib.unified_diff(source.read_text().splitlines(keepends=True), text.splitlines(keepends=True),
                                fromfile=str(source.relative_to(EXP)), tofile=f"mutation/{name}.mlir")
    (OUT / f"{name}.diff").write_text("".join(diff))
    print(f"wrote mutation/{name}.mlir and .diff")


def quadrant_sinkhorn():
    source = OPERATORS / "pre_big_fuse/m8/baseline/pre_big_fuse.m8.b1.mlir"
    text = source.read_text()
    merge = """            // 把这个象限的结果合并进 8×8 缓冲，行是 4qa + r，列是 4qb + c。
            %qa_row = arith.muli %qa, %c4 : index
            scf.for %r = %c0 to %c4 step %c1 {
              %row = arith.addi %qa_row, %r : index
              scf.for %c = %c0 to %c4 step %c1 {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %col = arith.addi %qb_col, %c : index
                memref.store %v, %cm[%row, %col] : memref<8x8xf32>
              }
            }
"""
    wrong = """            // 错误：每个 4×4 象限各自做 softmax 和 Sinkhorn，不合并跨象限的归约。
            %qa_row = arith.muli %qa, %c4 : index
            %qa_row_flat = arith.muli %qa_row, %c8 : index
            scf.for %r = %c0 to %c4 step %c1 {
              %first_value = memref.load %tile[%r, %c0] : memref<4x4xf32>
              %max = scf.for %c = %c1 to %c4 step %c1 iter_args(%acc = %first_value) -> (f32) {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %next = arith.maximumf %acc, %v : f32
                scf.yield %next : f32
              }
              %sum = scf.for %c = %c0 to %c4 step %c1 iter_args(%acc = %z) -> (f32) {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %shifted = arith.subf %v, %max : f32
                %e = math.exp %shifted : f32
                memref.store %e, %tile[%r, %c] : memref<4x4xf32>
                %next = arith.addf %acc, %e : f32
                scf.yield %next : f32
              }
              scf.for %c = %c0 to %c4 step %c1 {
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                %q = arith.divf %v, %sum : f32
                %next = arith.addf %q, %eps : f32
                memref.store %next, %tile[%r, %c] : memref<4x4xf32>
              }
            }
            func.call @normalize_axis4(%tile, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
            scf.for %round = %c1 to %c10 step %c1 {
              func.call @normalize_axis4(%tile, %rows, %eps) : (memref<4x4xf32>, i1, f32) -> ()
              func.call @normalize_axis4(%tile, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
            }
            scf.for %r = %c0 to %c4 step %c1 {
              %row_part = arith.muli %r, %c8 : index
              scf.for %c = %c0 to %c4 step %c1 {
                %j = arith.addi %qa_row_flat, %row_part : index
                %j2 = arith.addi %j, %qb_col : index
                %j3 = arith.addi %j2, %c : index
                %v = memref.load %tile[%r, %c] : memref<4x4xf32>
                memref.store %v, %comb[%tok, %j3] : memref<?x64xf32>
              }
            }
"""
    text = once(text, merge, wrong)
    start = "        // Sinkhorn 首轮：稳定行 softmax 后加 epsilon，再做带 epsilon 的列归一化。每行 8 个元素。\n"
    end = "        // 对应 TileLang 的 pre_apply_mix。每个 hidden 列按 8 个残差通道顺序累加。\n"
    first, last = text.index(start), text.index(end)
    assert first < last
    text = text[:first] + text[last:]
    helper = '''  // 4×4 的归一化步骤（与 M=4 原始版相同），供错误的“四个 4×4 各自归一化”使用。
  func.func private @normalize_axis4(%cm: memref<4x4xf32>, %columns: i1, %eps: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %zero = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c4 step %c1 {
      %sum = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %zero) -> (f32) {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<4x4xf32>
        %next = arith.addf %acc, %v : f32
        scf.yield %next : f32
      }
      %den = arith.addf %sum, %eps : f32
      scf.for %j = %c0 to %c4 step %c1 {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<4x4xf32>
        %q = arith.divf %v, %den : f32
        memref.store %q, %cm[%r, %c] : memref<4x4xf32>
      }
    }
    return
  }

'''
    text = once(text, "  func.func @pre_big_fuse(", helper + "  func.func @pre_big_fuse(")
    write("big_fuse-m8-tile-sinkhorn", source, mark(text, "pre_big_fuse M=8：comb 按四个 4×4 象限各自做 softmax 和 Sinkhorn。"))


def swap_split():
    source = OPERATORS / "pre_split_mixes/m8/baseline/pre_split_mixes.m8.b1.mlir"
    text = source.read_text()
    old = "                %comb_group = arith.subi %group, %c4 : index\n"
    new = """                // 错误：左右两个列块写反，组号 c 换成 c + 1 − 2 × (c mod 2)。
                %comb_c = arith.subi %group, %c4 : index
                %comb_half = arith.remui %comb_c, %c2 : index
                %comb_twice = arith.muli %comb_half, %c2 : index
                %comb_next = arith.addi %comb_c, %c1 : index
                %comb_group = arith.subi %comb_next, %comb_twice : index
"""
    text = once(text, old, new)
    write("split-m8-swap-comb-halves", source, mark(text, "pre_split_mixes M=8：comb 左右两个列块写反。"))


def swap_big():
    source = OPERATORS / "pre_big_fuse/m8/baseline/pre_big_fuse.m8.b1.mlir"
    text = source.read_text()
    old = """            %j = arith.addi %row_base, %c : index
            %v = memref.load %cm[%r, %c] : memref<8x8xf32>
"""
    new = """            // 错误：左右两个列块写反，列 c 换成 c XOR 4。
            %c_swapped = arith.xori %c, %c4 : index
            %j = arith.addi %row_base, %c_swapped : index
            %v = memref.load %cm[%r, %c] : memref<8x8xf32>
"""
    text = once(text, old, new)
    write("big_fuse-m8-swap-comb-halves", source, mark(text, "pre_big_fuse M=8：comb 左右两个列块写反。"))


def drop_tail(name, operator):
    source = OPERATORS / operator / f"m8/candidates/{operator}.m8.b4.mlir"
    text = source.read_text()
    target = "%tokens" if operator == "pre_big_fuse" else "%n"
    anchor = ("    %tokens = memref.dim %mul, %c1 : memref<?x?x80xf32>\n" if operator == "pre_big_fuse"
              else "    %n = memref.dim %x, %c0 : memref<?x80xf32>\n")
    text = once(text, anchor, anchor + (
        "    // 错误：只处理完整的块，漏写尾块。\n"
        "    %full_count = arith.divui " + target + ", %block : index\n"
        "    %full = arith.muli %full_count, %block : index\n"))
    text = once(text, f"      scf.for %start = %c0 to {target} step %block {{\n",
                "      scf.for %start = %c0 to %full step %block {\n")
    write(name, source, mark(text, f"{operator} M=8 B=4：只处理完整的块，漏写尾块。"))


def main():
    quadrant_sinkhorn()
    swap_split()
    swap_big()
    drop_tail("split-m8-b4-drop-tail", "pre_split_mixes")
    drop_tail("big_fuse-m8-b4-drop-tail", "pre_big_fuse")


if __name__ == "__main__":
    main()
