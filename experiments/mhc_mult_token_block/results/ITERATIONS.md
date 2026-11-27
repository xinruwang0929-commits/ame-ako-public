# ITERATIONS — `mhc_mult` × token 分块实验

本文件由 `scripts/record.py` 在每次正式评测之后追加，数字全部取自 `results/<算子>/m<M>/<标签>.json`，不手抄。
排名和结论见 `results/REPORT.md`；M=8 的语义依据见 `results/SEMANTICS.md`。

## Template

每个条目包含：编号、算子、M、B、标签、父版本、负责方、实际改动、MLIR 路径和哈希、
评测结果（是否全部通过、合计 kernel_ticks、完成数）、逐组 ticks 和指令数、相对本组 B=1 的变化、
与 B=1 输出是否逐位一致、失败记录（阶段、用例）。

- `kernel_ticks`：gem5 Atomic SE，从 C wrapper 入口到返回 `main` 后第一条指令。
- `instrs`：区间内的指令数；`mis`：其中地址 ≡ 2 (mod 4) 的 4 字节指令数（跨界取指，各多 1000 ticks）。
- 负责方：`Claude Code` = 基线适配（只做 M 参数化，不做优化）；`AKO4ALL` = 从本组 B=1 基线派生分块候选。

## Iterations
### exp-1 — `pre_split_mixes` M=4 B=1 — `b1`

- 父版本：kernels/pre_split_mixes/pre_split_mixes.mlir（历史原始版，每块 2 个 token）
- 负责方：Claude Code（基线适配）
- 实际改动：块大小 2 → 1，其余不变
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m4/baseline/pre_split_mixes.m4.b1.mlir`（sha256 `25e57fc01d2ea725`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 550,552,000
- 指令数：410,932 条，跨界取指 139,620 次；算子代码整体平移 2 字节后的合计 578,164,000（布局敏感性诊断，不参与排名）

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 4,990,000 | 3911 | 1079 |
| two-tokens | 2 | pass | 11,124,000 | 7621 | 3503 |
| three-tokens-tail-b2 | 3 | pass | 14,530,000 | 11328 | 3202 |
| four-tokens-full-b4 | 4 | pass | 19,314,000 | 15047 | 4267 |
| five-tokens | 5 | pass | 27,426,000 | 18769 | 8657 |
| seven-tokens | 7 | pass | 38,258,000 | 26174 | 12084 |
| eight-tokens-full-b8 | 8 | pass | 38,426,000 | 29905 | 8521 |
| nine-tokens-tail-b8 | 9 | pass | 49,142,000 | 33618 | 15524 |
| eleven-tokens-tail-b8 | 11 | pass | 59,986,000 | 41032 | 18954 |
| thirteen-tokens-quadrant | 13 | pass | 62,274,000 | 48446 | 13828 |
| fourteen-tokens-tail-b4 | 14 | pass | 67,078,000 | 52180 | 14898 |
| sixteen-tokens-multi-full | 16 | pass | 76,586,000 | 59573 | 17013 |
| seventeen-tokens-multi-tail | 17 | pass | 81,418,000 | 63328 | 18090 |
### exp-2 — `pre_big_fuse` M=4 B=1 — `b1`

- 父版本：kernels/pre_big_fuse/pre_big_fuse.mlir（历史原始版）
- 负责方：Claude Code（基线适配）
- 实际改动：逐字节拷贝，没有改动
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m4/baseline/pre_big_fuse.m4.b1.mlir`（sha256 `7a73388dc960232b`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 2,110,087,000
- 指令数：1,699,579 条，跨界取指 410,508 次；算子代码整体平移 2 字节后的合计 2,110,552,000（布局敏感性诊断，不参与排名）

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 18,093,000 | 14397 | 3696 |
| two-tokens | 2 | pass | 35,955,000 | 29469 | 6486 |
| three-tokens-tail-b4 | 3 | pass | 58,321,000 | 46600 | 11721 |
| four-tokens-full-b4 | 4 | pass | 77,195,000 | 62876 | 14319 |
| five-tokens | 5 | pass | 94,683,000 | 75649 | 19034 |
| seven-tokens | 7 | pass | 132,291,000 | 105476 | 26815 |
| eight-tokens-full-b8 | 8 | pass | 165,132,000 | 133738 | 31394 |
| nine-tokens-tail-b8 | 9 | pass | 169,037,000 | 134917 | 34120 |
| eleven-tokens-tail-b8 | 11 | pass | 218,471,000 | 177458 | 41013 |
| thirteen-tokens-quadrant | 13 | pass | 247,033,000 | 197418 | 49615 |
| fourteen-tokens-tail-b4 | 14 | pass | 285,310,000 | 228621 | 56689 |
| sixteen-tokens-multi-full | 16 | pass | 316,615,000 | 252868 | 63747 |
| seventeen-tokens-multi-tail | 17 | pass | 291,951,000 | 240092 | 51859 |
### exp-3 — `pre_split_mixes` M=8 B=1 — `b1`

- 父版本：operators/pre_split_mixes/m4/baseline/pre_split_mixes.m4.b1.mlir（M=4 的 B=1 基线）
- 负责方：Claude Code（基线适配）
- 实际改动：类型改 80/8/64，4 列一组的组数 6 → 20，scale 段下标 min(组号 / 2, 2)，输出列 = (组号 mod 2) × 4 + lane；块大小仍为 1
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m8/baseline/pre_split_mixes.m8.b1.mlir`（sha256 `7d8580fd9791afb9`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 1,818,265,000
- 指令数：1,235,663 条，跨界取指 582,602 次；算子代码整体平移 2 字节后的合计 1,559,792,000（布局敏感性诊断，不参与排名）

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 17,283,000 | 11402 | 5881 |
| two-tokens | 2 | pass | 34,305,000 | 22610 | 11695 |
| three-tokens-tail-b2 | 3 | pass | 51,339,000 | 33827 | 17512 |
| four-tokens-full-b4 | 4 | pass | 54,740,000 | 45047 | 9693 |
| five-tokens | 5 | pass | 68,365,000 | 56255 | 12110 |
| seven-tokens | 7 | pass | 119,415,000 | 78650 | 40765 |
| eight-tokens-full-b8 | 8 | pass | 109,252,000 | 89888 | 19364 |
| nine-tokens-tail-b8 | 9 | pass | 153,499,000 | 101096 | 52403 |
| eleven-tokens-tail-b8 | 11 | pass | 187,579,000 | 123539 | 64040 |
| thirteen-tokens-quadrant | 13 | pass | 221,567,000 | 145913 | 75654 |
| fourteen-tokens-tail-b4 | 14 | pass | 238,629,000 | 157151 | 81478 |
| sixteen-tokens-multi-full | 16 | pass | 272,605,000 | 179516 | 93089 |
| seventeen-tokens-multi-tail | 17 | pass | 289,687,000 | 190769 | 98918 |
### exp-4 — `pre_big_fuse` M=8 B=1 — `b1`

- 父版本：operators/pre_big_fuse/m4/baseline/pre_big_fuse.m4.b1.mlir（M=4 的 B=1 基线）
- 负责方：Claude Code（基线适配）
- 实际改动：类型改 80/8/64，RMS 分母 8H，pre/post 各两个 4 列组，comb 用四个 4×4 tile 做仿射后合并进 8×8 缓冲，softmax 和 Sinkhorn 的归约覆盖 8 个元素，pre_apply 求和覆盖 8 个通道；块大小仍为 1
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m8/baseline/pre_big_fuse.m8.b1.mlir`（sha256 `10b378a90a68b054`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 7,422,455,000
- 指令数：6,003,688 条，跨界取指 1,418,746 次；算子代码整体平移 2 字节后的合计 7,326,565,000（布局敏感性诊断，不参与排名）

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 61,982,000 | 51903 | 10078 |
| two-tokens | 2 | pass | 126,269,000 | 105809 | 20459 |
| three-tokens-tail-b4 | 3 | pass | 196,115,000 | 164199 | 31915 |
| four-tokens-full-b4 | 4 | pass | 276,748,000 | 221354 | 55392 |
| five-tokens | 5 | pass | 336,763,000 | 269845 | 66916 |
| seven-tokens | 7 | pass | 464,853,000 | 373835 | 91016 |
| eight-tokens-full-b8 | 8 | pass | 549,754,000 | 460302 | 89451 |
| nine-tokens-tail-b8 | 9 | pass | 575,234,000 | 481419 | 93814 |
| eleven-tokens-tail-b8 | 11 | pass | 772,626,000 | 617985 | 154639 |
| thirteen-tokens-quadrant | 13 | pass | 877,903,000 | 703459 | 174442 |
| fourteen-tokens-tail-b4 | 14 | pass | 995,875,000 | 795212 | 200661 |
| sixteen-tokens-multi-full | 16 | pass | 1,098,071,000 | 881370 | 216699 |
| seventeen-tokens-multi-tail | 17 | pass | 1,090,262,000 | 876996 | 213264 |
### exp-5 — `pre_split_mixes` M=4 B=2 — `b2`

- 父版本：本组 B=1 基线 m4/baseline/pre_split_mixes.m4.b1.mlir。文本上由 B=4 候选（m4/candidates/pre_split_mixes.m4.b4.mlir）用 scripts/derive_blocks.py 把块大小常量 4 改成 2 得到
- 负责方：AKO4ALL
- 实际改动：块大小 1 → 2（循环步长和有效行上限），其余不变。tile 行对应 token、列对应通道；超出有效行的行填零
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m4/candidates/pre_split_mixes.m4.b2.mlir`（sha256 `2b1bfb8a19e2e303`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 412,782,000
- 指令数：294,899 条，跨界取指 117,883 次；算子代码整体平移 2 字节后的合计 400,323,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（550,552,000）：412,782,000，-25.02%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 5,674,000 | 3910 | 1764 |
| two-tokens | 2 | pass | 7,054,000 | 5346 | 1708 |
| three-tokens-tail-b2 | 3 | pass | 13,071,000 | 9052 | 4019 |
| four-tokens-full-b4 | 4 | pass | 15,052,000 | 10497 | 4555 |
| five-tokens | 5 | pass | 18,649,000 | 14218 | 4431 |
| seven-tokens | 7 | pass | 25,435,000 | 19348 | 6087 |
| eight-tokens-full-b8 | 8 | pass | 29,878,000 | 20805 | 9073 |
| nine-tokens-tail-b8 | 9 | pass | 32,273,000 | 24517 | 7756 |
| eleven-tokens-tail-b8 | 11 | pass | 39,071,000 | 29656 | 9415 |
| thirteen-tokens-quadrant | 13 | pass | 50,100,000 | 34795 | 15305 |
| fourteen-tokens-tail-b4 | 14 | pass | 52,101,000 | 36255 | 15846 |
| sixteen-tokens-multi-full | 16 | pass | 59,466,000 | 41373 | 18093 |
| seventeen-tokens-multi-tail | 17 | pass | 64,958,000 | 45127 | 19831 |
### exp-6 — `pre_split_mixes` M=4 B=4 — `b4`

- 父版本：本组 B=1 基线 m4/baseline/pre_split_mixes.m4.b1.mlir（由 scripts/derive_blocks.py 生成）
- 负责方：AKO4ALL
- 实际改动：块大小 1 → 4（循环步长和有效行上限改成常量 %block），其余不变。tile 行对应 token、列对应通道；超出有效行的行填零、不读输入也不写输出
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m4/candidates/pre_split_mixes.m4.b4.mlir`（sha256 `749609d19eb10c4e`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 328,602,000
- 指令数：235,747 条，跨界取指 92,855 次；算子代码整体平移 2 字节后的合计 323,533,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（550,552,000）：328,602,000，-40.31%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 5,674,000 | 3910 | 1764 |
| two-tokens | 2 | pass | 7,053,000 | 5345 | 1708 |
| three-tokens-tail-b2 | 3 | pass | 9,606,000 | 6777 | 2829 |
| four-tokens-full-b4 | 4 | pass | 11,587,000 | 8222 | 3365 |
| five-tokens | 5 | pass | 15,923,000 | 11943 | 3980 |
| seven-tokens | 7 | pass | 19,983,000 | 14798 | 5185 |
| eight-tokens-full-b8 | 8 | pass | 22,948,000 | 16255 | 6693 |
| nine-tokens-tail-b8 | 9 | pass | 26,821,000 | 19967 | 6854 |
| eleven-tokens-tail-b8 | 11 | pass | 30,893,000 | 22831 | 8062 |
| thirteen-tokens-quadrant | 13 | pass | 39,705,000 | 27970 | 11735 |
| fourteen-tokens-tail-b4 | 14 | pass | 41,705,000 | 29429 | 12276 |
| sixteen-tokens-multi-full | 16 | pass | 45,606,000 | 32273 | 13333 |
| seventeen-tokens-multi-tail | 17 | pass | 51,098,000 | 36027 | 15071 |
### exp-7 — `pre_split_mixes` M=4 B=8 — `b8`

- 父版本：本组 B=1 基线 m4/baseline/pre_split_mixes.m4.b1.mlir；子块体取自 B=4 候选 m4/candidates/pre_split_mixes.m4.b4.mlir（由 scripts/derive_blocks.py 生成）
- 负责方：AKO4ALL
- 实际改动：块大小 4 → 8：每块最多 8 个 token，子块数 = ceil(有效行数 / 4)，每个子块最多 4 行。子块体与 B=4 候选的块体逐行相同；块体之外只增加子块循环的控制代码，不把任何准备操作提到子块循环之外
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m4/candidates/pre_split_mixes.m4.b8.mlir`（sha256 `6cc6ef0a9f3cfc7d`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 329,698,000
- 指令数：236,468 条，跨界取指 93,230 次；算子代码整体平移 2 字节后的合计 324,491,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（550,552,000）：329,698,000，-40.12%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 5,733,000 | 3944 | 1789 |
| two-tokens | 2 | pass | 7,091,000 | 5379 | 1712 |
| three-tokens-tail-b2 | 3 | pass | 9,665,000 | 6811 | 2854 |
| four-tokens-full-b4 | 4 | pass | 11,646,000 | 8256 | 3390 |
| five-tokens | 5 | pass | 15,964,000 | 11980 | 3984 |
| seven-tokens | 7 | pass | 20,024,000 | 14835 | 5189 |
| eight-tokens-full-b8 | 8 | pass | 23,014,000 | 16293 | 6721 |
| nine-tokens-tail-b8 | 9 | pass | 26,900,000 | 20038 | 6862 |
| eleven-tokens-tail-b8 | 11 | pass | 30,972,000 | 22902 | 8070 |
| thirteen-tokens-quadrant | 13 | pass | 39,834,000 | 28044 | 11790 |
| fourteen-tokens-tail-b4 | 14 | pass | 41,834,000 | 29503 | 12331 |
| sixteen-tokens-multi-full | 16 | pass | 45,736,000 | 32348 | 13388 |
| seventeen-tokens-multi-tail | 17 | pass | 51,285,000 | 36135 | 15150 |
### exp-8 — `pre_split_mixes` M=8 B=2 — `b2`

- 父版本：本组 B=1 基线 m8/baseline/pre_split_mixes.m8.b1.mlir。文本上由 B=4 候选（m8/candidates/pre_split_mixes.m8.b4.mlir）用 scripts/derive_blocks.py 把块大小常量 4 改成 2 得到
- 负责方：AKO4ALL
- 实际改动：块大小 1 → 2（循环步长和有效行上限），其余不变。tile 行对应 token、列对应通道；M=8 的 8 个通道仍是两个 4 列组；超出有效行的行填零
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m8/candidates/pre_split_mixes.m8.b2.mlir`（sha256 `8d2488c861a5df21`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 1,242,651,000
- 指令数：845,862 条，跨界取指 396,789 次；算子代码整体平移 2 字节后的合计 1,074,233,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（1,818,265,000）：1,242,651,000，-31.66%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 17,282,000 | 11401 | 5881 |
| two-tokens | 2 | pass | 22,615,000 | 14967 | 7648 |
| three-tokens-tail-b2 | 3 | pass | 39,648,000 | 26183 | 13465 |
| four-tokens-full-b4 | 4 | pass | 36,506,000 | 29761 | 6745 |
| five-tokens | 5 | pass | 50,130,000 | 40968 | 9162 |
| seven-tokens | 7 | pass | 84,344,000 | 55720 | 28624 |
| eight-tokens-full-b8 | 8 | pass | 72,784,000 | 59316 | 13468 |
| nine-tokens-tail-b8 | 9 | pass | 106,738,000 | 70523 | 36215 |
| eleven-tokens-tail-b8 | 11 | pass | 129,128,000 | 85323 | 43805 |
| thirteen-tokens-quadrant | 13 | pass | 151,426,000 | 100054 | 51372 |
| fourteen-tokens-tail-b4 | 14 | pass | 156,799,000 | 103650 | 53149 |
| sixteen-tokens-multi-full | 16 | pass | 179,085,000 | 118372 | 60713 |
| seventeen-tokens-multi-tail | 17 | pass | 196,166,000 | 129624 | 66542 |
### exp-9 — `pre_split_mixes` M=8 B=4 — `b4`

- 父版本：本组 B=1 基线 m8/baseline/pre_split_mixes.m8.b1.mlir（由 scripts/derive_blocks.py 生成）
- 负责方：AKO4ALL
- 实际改动：块大小 1 → 4（循环步长和有效行上限改成常量 %block），其余不变。tile 行对应 token、列对应通道；M=8 的 8 个通道仍是两个 4 列组；超出有效行的行填零、不读输入也不写输出
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m8/candidates/pre_split_mixes.m8.b4.mlir`（sha256 `67b0eb9c309647ef`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 949,001,000
- 指令数：647,142 条，跨界取指 301,859 次；算子代码整体平移 2 字节后的合计 826,897,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（1,818,265,000）：949,001,000，-47.81%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 17,282,000 | 11401 | 5881 |
| two-tokens | 2 | pass | 22,614,000 | 14966 | 7648 |
| three-tokens-tail-b2 | 3 | pass | 27,958,000 | 18540 | 9418 |
| four-tokens-full-b4 | 4 | pass | 27,389,000 | 22118 | 5271 |
| five-tokens | 5 | pass | 41,013,000 | 33325 | 7688 |
| seven-tokens | 7 | pass | 60,964,000 | 40434 | 20530 |
| eight-tokens-full-b8 | 8 | pass | 54,550,000 | 44030 | 10520 |
| nine-tokens-tail-b8 | 9 | pass | 83,358,000 | 55237 | 28121 |
| eleven-tokens-tail-b8 | 11 | pass | 94,058,000 | 62394 | 31664 |
| thirteen-tokens-quadrant | 13 | pass | 116,356,000 | 77125 | 39231 |
| fourteen-tokens-tail-b4 | 14 | pass | 121,728,000 | 80720 | 41008 |
| sixteen-tokens-multi-full | 16 | pass | 132,325,000 | 87800 | 44525 |
| seventeen-tokens-multi-tail | 17 | pass | 149,406,000 | 99052 | 50354 |
### exp-10 — `pre_split_mixes` M=8 B=8 — `b8`

- 父版本：本组 B=1 基线 m8/baseline/pre_split_mixes.m8.b1.mlir；子块体取自 B=4 候选 m8/candidates/pre_split_mixes.m8.b4.mlir（由 scripts/derive_blocks.py 生成）
- 负责方：AKO4ALL
- 实际改动：块大小 4 → 8：每块最多 8 个 token，子块数 = ceil(有效行数 / 4)，每个子块最多 4 行。子块体与 B=4 候选的块体逐行相同；块体之外只增加子块循环的控制代码，不把任何准备操作提到子块循环之外
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_split_mixes/m8/candidates/pre_split_mixes.m8.b8.mlir`（sha256 `71e0814c876a3ad6`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 949,988,000
- 指令数：647,942 条，跨界取指 302,046 次；算子代码整体平移 2 字节后的合计 828,135,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（1,818,265,000）：949,988,000，-47.75%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 17,325,000 | 11440 | 5885 |
| two-tokens | 2 | pass | 22,657,000 | 15005 | 7652 |
| three-tokens-tail-b2 | 3 | pass | 28,001,000 | 18579 | 9422 |
| four-tokens-full-b4 | 4 | pass | 27,454,000 | 22157 | 5297 |
| five-tokens | 5 | pass | 41,084,000 | 33367 | 7717 |
| seven-tokens | 7 | pass | 61,010,000 | 40476 | 20534 |
| eight-tokens-full-b8 | 8 | pass | 54,622,000 | 44073 | 10549 |
| nine-tokens-tail-b8 | 9 | pass | 83,449,000 | 55315 | 28134 |
| eleven-tokens-tail-b8 | 11 | pass | 94,149,000 | 62472 | 31677 |
| thirteen-tokens-quadrant | 13 | pass | 116,450,000 | 77206 | 39244 |
| fourteen-tokens-tail-b4 | 14 | pass | 121,822,000 | 80801 | 41021 |
| sixteen-tokens-multi-full | 16 | pass | 132,420,000 | 87882 | 44538 |
| seventeen-tokens-multi-tail | 17 | pass | 149,545,000 | 99169 | 50376 |
### exp-11 — `pre_big_fuse` M=4 B=4 — `b4`

- 父版本：本组 B=1 基线 m4/baseline/pre_big_fuse.m4.b1.mlir（历史原始版的逐字节拷贝）
- 负责方：AKO4ALL
- 实际改动：每块最多 4 个 token。pre/post 的 tile 行对应 token、列对应通道，块内每个 token 自己的 RMS 先按行算好；comb 每个 token 仍是自己的 4×4 矩阵，Sinkhorn 实现不变；pre_apply 对块内每个 token 各做一次。分片累加顺序、归约实现、指数和倒数算法、scale/bias 复用策略（每个 tile 单独打包）都没有改
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m4/candidates/pre_big_fuse.m4.b4.mlir`（sha256 `2dd43a2ff7f54dae`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 2,050,364,000
- 指令数：1,655,655 条，跨界取指 394,688 次；算子代码整体平移 2 字节后的合计 2,043,728,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（2,110,087,000）：2,050,364,000，-2.83%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 18,556,000 | 14703 | 3851 |
| two-tokens | 2 | pass | 35,337,000 | 29113 | 6223 |
| three-tokens-tail-b4 | 3 | pass | 56,954,000 | 45516 | 11436 |
| four-tokens-full-b4 | 4 | pass | 74,533,000 | 61130 | 13402 |
| five-tokens | 5 | pass | 92,736,000 | 74209 | 18525 |
| seven-tokens | 7 | pass | 128,718,000 | 102558 | 26158 |
| eight-tokens-full-b8 | 8 | pass | 158,622,000 | 129948 | 28673 |
| nine-tokens-tail-b8 | 9 | pass | 164,797,000 | 131686 | 33109 |
| eleven-tokens-tail-b8 | 11 | pass | 210,343,000 | 172603 | 37739 |
| thirteen-tokens-quadrant | 13 | pass | 240,308,000 | 192470 | 47836 |
| fourteen-tokens-tail-b4 | 14 | pass | 278,051,000 | 222643 | 55406 |
| sixteen-tokens-multi-full | 16 | pass | 308,041,000 | 245302 | 62737 |
| seventeen-tokens-multi-tail | 17 | pass | 283,368,000 | 233774 | 49593 |
### exp-12 — `pre_big_fuse` M=4 B=2 — `b2`

- 父版本：本组 B=1 基线 m4/baseline/pre_big_fuse.m4.b1.mlir。文本上由 B=4 候选（m4/candidates/pre_big_fuse.m4.b4.mlir）用 scripts/derive_blocks.py 把块大小常量 4 改成 2 得到
- 负责方：AKO4ALL
- 实际改动：块大小 2：除每块的 token 数常量从 4 改成 2 外，与 B=4 候选逐字节相同
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m4/candidates/pre_big_fuse.m4.b2.mlir`（sha256 `4e3d4736a4aa78b2`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 2,083,365,000
- 指令数：1,679,583 条，跨界取指 403,761 次；算子代码整体平移 2 字节后的合计 2,074,497,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（2,110,087,000）：2,083,365,000，-1.27%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 18,556,000 | 14703 | 3851 |
| two-tokens | 2 | pass | 35,341,000 | 29117 | 6223 |
| three-tokens-tail-b4 | 3 | pass | 58,366,000 | 46436 | 11928 |
| four-tokens-full-b4 | 4 | pass | 75,573,000 | 62050 | 13522 |
| five-tokens | 5 | pass | 94,148,000 | 75129 | 19017 |
| seven-tokens | 7 | pass | 131,542,000 | 104398 | 27142 |
| eight-tokens-full-b8 | 8 | pass | 160,702,000 | 131788 | 28913 |
| nine-tokens-tail-b8 | 9 | pass | 167,621,000 | 133526 | 34093 |
| eleven-tokens-tail-b8 | 11 | pass | 213,463,000 | 175363 | 38099 |
| thirteen-tokens-quadrant | 13 | pass | 244,544,000 | 195230 | 49312 |
| fourteen-tokens-tail-b4 | 14 | pass | 282,292,000 | 225407 | 56883 |
| sixteen-tokens-multi-full | 16 | pass | 313,689,000 | 248982 | 64705 |
| seventeen-tokens-multi-tail | 17 | pass | 287,528,000 | 237454 | 50073 |
### exp-13 — `pre_big_fuse` M=4 B=8 — `b8`

- 父版本：本组 B=1 基线 m4/baseline/pre_big_fuse.m4.b1.mlir；子块体取自 B=4 候选 m4/candidates/pre_big_fuse.m4.b4.mlir（由 scripts/derive_blocks.py 生成）
- 负责方：AKO4ALL
- 实际改动：块大小 8：每块最多 8 个 token，子块数 = ceil(有效行数 / 4)，每个子块最多 4 行。子块体与 B=4 候选的块体逐行相同；块体之外只增加子块循环的控制代码，不把任何准备操作提到子块循环之外
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m4/candidates/pre_big_fuse.m4.b8.mlir`（sha256 `67bc9711f6b7b557`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 2,030,784,000
- 指令数：1,646,809 条，跨界取指 383,957 次；算子代码整体平移 2 字节后的合计 2,039,500,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（2,110,087,000）：2,030,784,000，-3.76%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 18,350,000 | 14675 | 3674 |
| two-tokens | 2 | pass | 35,420,000 | 29053 | 6365 |
| three-tokens-tail-b4 | 3 | pass | 56,186,000 | 45296 | 10889 |
| four-tokens-full-b4 | 4 | pass | 74,470,000 | 60878 | 13590 |
| five-tokens | 5 | pass | 92,024,000 | 73943 | 18080 |
| seven-tokens | 7 | pass | 125,792,000 | 101892 | 23899 |
| eight-tokens-full-b8 | 8 | pass | 158,939,000 | 128883 | 30054 |
| nine-tokens-tail-b8 | 9 | pass | 162,645,000 | 131122 | 31522 |
| eleven-tokens-tail-b8 | 11 | pass | 210,885,000 | 171415 | 39468 |
| thirteen-tokens-quadrant | 13 | pass | 238,292,000 | 191740 | 46551 |
| fourteen-tokens-tail-b4 | 14 | pass | 274,432,000 | 221201 | 53230 |
| sixteen-tokens-multi-full | 16 | pass | 299,545,000 | 243173 | 56371 |
| seventeen-tokens-multi-tail | 17 | pass | 283,804,000 | 233538 | 50264 |
### exp-14 — `pre_big_fuse` M=8 B=4 — `b4`

- 父版本：本组 B=1 基线 m8/baseline/pre_big_fuse.m8.b1.mlir
- 负责方：AKO4ALL
- 实际改动：每块最多 4 个 token。pre/post 的 tile 行对应 token、列对应通道，块内每个 token 自己的 RMS 先按行算好；M=8 的 8 个通道仍是两个 4 列组；comb 每个 token 仍是自己的 8×8 矩阵（四个 4×4 tile 做仿射后合并），Sinkhorn 实现不变，对块内每个 token 各做一次；pre_apply 对块内每个 token 各做一次。分片累加顺序、归约实现、指数和倒数算法、scale/bias 复用策略（每个 tile 单独打包）、comb 的 tile 划分和合并方式都没有改
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m8/candidates/pre_big_fuse.m8.b4.mlir`（sha256 `de6c818b1d70af4e`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 7,337,681,000
- 指令数：5,993,978 条，跨界取指 1,343,682 次；算子代码整体平移 2 字节后的合计 7,363,204,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（7,422,455,000）：7,337,681,000，-1.14%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 63,705,000 | 52708 | 10996 |
| two-tokens | 2 | pass | 128,103,000 | 106043 | 22059 |
| three-tokens-tail-b4 | 3 | pass | 198,828,000 | 164182 | 34645 |
| four-tokens-full-b4 | 4 | pass | 271,657,000 | 221410 | 50245 |
| five-tokens | 5 | pass | 331,865,000 | 270382 | 61481 |
| seven-tokens | 7 | pass | 455,773,000 | 370990 | 84781 |
| eight-tokens-full-b8 | 8 | pass | 561,435,000 | 461690 | 99744 |
| nine-tokens-tail-b8 | 9 | pass | 580,049,000 | 479928 | 100120 |
| eleven-tokens-tail-b8 | 11 | pass | 759,075,000 | 618552 | 140521 |
| thirteen-tokens-quadrant | 13 | pass | 862,542,000 | 702820 | 159720 |
| fourteen-tokens-tail-b4 | 14 | pass | 979,479,000 | 798482 | 180995 |
| sixteen-tokens-multi-full | 16 | pass | 1,076,501,000 | 876462 | 200037 |
| seventeen-tokens-multi-tail | 17 | pass | 1,068,669,000 | 870329 | 198338 |
### exp-15 — `pre_big_fuse` M=8 B=2 — `b2`

- 父版本：本组 B=1 基线 m8/baseline/pre_big_fuse.m8.b1.mlir。文本上由 B=4 候选（m8/candidates/pre_big_fuse.m8.b4.mlir）用 scripts/derive_blocks.py 把块大小常量 4 改成 2 得到
- 负责方：AKO4ALL
- 实际改动：块大小 2：除每块的 token 数常量从 4 改成 2 外，与 B=4 候选逐字节相同
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m8/candidates/pre_big_fuse.m8.b2.mlir`（sha256 `ec4ef17d05cfdd80`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 7,394,869,000
- 指令数：6,038,082 条，跨界取指 1,356,766 次；算子代码整体平移 2 字节后的合计 7,423,736,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（7,422,455,000）：7,394,869,000，-0.37%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 63,705,000 | 52708 | 10996 |
| two-tokens | 2 | pass | 128,108,000 | 106047 | 22060 |
| three-tokens-tail-b4 | 3 | pass | 201,196,000 | 165878 | 35317 |
| four-tokens-full-b4 | 4 | pass | 273,816,000 | 223106 | 50708 |
| five-tokens | 5 | pass | 334,024,000 | 272078 | 61944 |
| seven-tokens | 7 | pass | 460,091,000 | 374382 | 85707 |
| eight-tokens-full-b8 | 8 | pass | 566,171,000 | 465082 | 101088 |
| nine-tokens-tail-b8 | 9 | pass | 584,785,000 | 483320 | 101464 |
| eleven-tokens-tail-b8 | 11 | pass | 765,552,000 | 623640 | 141910 |
| thirteen-tokens-quadrant | 13 | pass | 869,019,000 | 707908 | 161109 |
| fourteen-tokens-tail-b4 | 14 | pass | 985,960,000 | 803574 | 182384 |
| sixteen-tokens-multi-full | 16 | pass | 1,085,137,000 | 883246 | 201889 |
| seventeen-tokens-multi-tail | 17 | pass | 1,077,305,000 | 877113 | 200190 |
### exp-16 — `pre_big_fuse` M=8 B=8 — `b8`

- 父版本：本组 B=1 基线 m8/baseline/pre_big_fuse.m8.b1.mlir；子块体取自 B=4 候选 m8/candidates/pre_big_fuse.m8.b4.mlir（由 scripts/derive_blocks.py 生成）
- 负责方：AKO4ALL
- 实际改动：块大小 8：每块最多 8 个 token，子块数 = ceil(有效行数 / 4)，每个子块最多 4 行。子块体与 B=4 候选的块体逐行相同；块体之外只增加子块循环的控制代码，不把任何准备操作提到子块循环之外
- MLIR：`/home/wangxinru/ame-ako-public.xpeRNH/experiments/mhc_mult_token_block/operators/pre_big_fuse/m8/candidates/pre_big_fuse.m8.b8.mlir`（sha256 `7e1276ff4de0e255`）
- 结果：passed=True，完成 13/13，合计 kernel_ticks = 7,346,883,000
- 指令数：5,996,070 条，跨界取指 1,350,796 次；算子代码整体平移 2 字节后的合计 7,359,027,000（布局敏感性诊断，不参与排名）
- 相对本组 B=1 基线（7,422,455,000）：7,346,883,000，-1.02%（负数表示更快）
- 与 B=1 基线的输出逐位一致（输出十六进制文本的 sha256 相同）：13/13 组

| 用例 | N | 状态 | kernel_ticks | 指令数 | 跨界取指 |
|---|---|---|---|---|---|
| single-token | 1 | pass | 63,468,000 | 52778 | 10688 |
| two-tokens | 2 | pass | 127,837,000 | 106119 | 21717 |
| three-tokens-tail-b4 | 3 | pass | 198,603,000 | 164264 | 34337 |
| four-tokens-full-b4 | 4 | pass | 271,986,000 | 221498 | 50487 |
| five-tokens | 5 | pass | 332,593,000 | 270487 | 62105 |
| seven-tokens | 7 | pass | 457,063,000 | 371107 | 85955 |
| eight-tokens-full-b8 | 8 | pass | 561,420,000 | 461814 | 99604 |
| nine-tokens-tail-b8 | 9 | pass | 579,016,000 | 480122 | 98892 |
| eleven-tokens-tail-b8 | 11 | pass | 759,980,000 | 618758 | 141221 |
| thirteen-tokens-quadrant | 13 | pass | 864,127,000 | 703049 | 161077 |
| fourteen-tokens-tail-b4 | 14 | pass | 980,155,000 | 798717 | 181437 |
| sixteen-tokens-multi-full | 16 | pass | 1,078,760,000 | 876710 | 202049 |
| seventeen-tokens-multi-tail | 17 | pass | 1,071,875,000 | 870647 | 201227 |

## Summary

由 `scripts/summarize.py` 生成。完整表格和归因见 `REPORT.md`。

| 算子 | M | B=1 | B=2 | B=4 | B=8 | 本组已测候选中最快 |
|---|---|---|---|---|---|---|
| pre_split_mixes | 4 | 550,552,000 | 412,782,000 | 328,602,000 | 329,698,000 | B=4 |
| pre_split_mixes | 8 | 1,818,265,000 | 1,242,651,000 | 949,001,000 | 949,988,000 | B=4 |
| pre_big_fuse | 4 | 2,110,087,000 | 2,083,365,000 | 2,050,364,000 | 2,030,784,000 | B=8 |
| pre_big_fuse | 8 | 7,422,455,000 | 7,394,869,000 | 7,337,681,000 | 7,346,883,000 | B=4 |
