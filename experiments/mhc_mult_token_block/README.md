# 实验：`mhc_mult` 是否影响最优 token 分块

在 `ame-ako-public` 仓库内做的独立实验：固定编译器、gem5 Atomic SE 配置、计时区间和物理 4×4 FP32 AME tile，
对 `pre_split_mixes` 和 `pre_big_fuse` 各比较 M（`mhc_mult`）∈ {4, 8} × B（token 分块）∈ {1, 2, 4, 8}，共 16 个候选。

结论、排名和归因见 [`results/REPORT.md`](results/REPORT.md)。M=8 的语义依据见 [`results/SEMANTICS.md`](results/SEMANTICS.md)。
每个基线和候选的父版本、负责方、改动和逐组结果见 [`results/ITERATIONS.md`](results/ITERATIONS.md)。

## 实验问题

1. 在每个算子上，M 从 4 改为 8 后，最快的 B 是否改变？
2. 在 M=8 时，B=8 相比 B=4 的收益来自哪里？
3. 单 token、满块、尾块、多块输入是否有不同赢家？

## 固定配置

| 项 | 值 |
|---|---|
| 编译 | `build/ame-dialect/buddy/bin/{buddy-opt,buddy-translate,buddy-llc}`、`build/ame-dialect/llvm/bin/{clang,llvm-mc,llvm-objdump}`，参数与 `scripts/<算子>/run-ame-dialect.sh` 逐条相同 |
| 链接 | `~/AME_gem5/toolchain/install/bin/ld.lld -m elf64lriscv -static -e _start --no-relax start.o guest_write.o driver.o kernel.o` |
| 仿真 | `~/AME_gem5/build/RISCV/gem5.opt`，Atomic SE，`run-se.py` 只把 ISA 扩展从 `"M", "Zicsr"` 改成 `"M", "F", "D", "Zcd", "Zicsr"` |
| 计时 | `kernel_ticks`：C wrapper 入口到返回 `main` 后第一条指令。等于 1000 ×（指令数 + 地址 ≡ 2 (mod 4) 的 4 字节指令数）。例外见 `results/REPORT.md` 第 9 节：栈帧较大的 `pre_big_fuse` 内核里，第一条写入尚未映射栈页的 `sw` 多 1000–2000 ticks，每个用例一次 |
| tile | FP32 物理 4×4 AME tile |
| 校验 | MutaKernel：`pre_split_mixes` 用 `validate_pair`（FP32 rtol 1e-5 / atol 1e-6）；`pre_big_fuse` 用 `compare_outputs`（FP32 rtol 2e-6 / atol 2e-7），`layer_input` 按 BF16 原始位比较 |
| 用例 | 每个算子、每个 M 13 组，冻结在 `operators/<算子>/cases/cases.json`，sha256 记在 `FROZEN.json` |

## 目录

```text
scripts/
  common.py          路径、工具链位置、哈希、子进程调用
  pipeline.py        一个用例的流水线：编译 → 链接 → gem5 → 计时 → 解码
  history.py         历史复现（两个 M=4 原始版）
  evaluate.py        评测一个候选的全部用例
  record.py          把一次评测追加到 results/ITERATIONS.md
  cycle.sh           评测 → 记录 → 定点提交
  derive_blocks.py   AKO4ALL 的派生工具：B=4 → B=2、B=8
  crosscheck.py      独立 CPU 参考的交叉核对
  make_mutants.py    生成负对照
  mutation_check.py  负对照必须被判错
  trace_compare.py   指令流归因（需要 evaluate.py --keep-trace 的跟踪）
  fastest.py         保存每组最快通过版并复跑核对
  summarize.py       生成 REPORT.md
operators/
  pre_split_mixes/   cases/、reference/、harness/、opspec.py、m4/、m8/
  pre_big_fuse/      同样结构
mutation/            负对照的 MLIR 和与来源文件的 diff
runs/                (不入库) 每次运行的产物
results/             评测 JSON、ITERATIONS.md、SEMANTICS.md、REPORT.md、attribution/、history/、mutation/
```

`m4/`、`m8/` 下各有 `baseline/`（B=1）和 `candidates/`（B=2、4、8）。四个 B=1 基线是 Claude Code 的基线适配，
十二个分块候选由 AKO4ALL 生成；每个文件的头部注释写明父版本和改动。

## 环境

- 评测用的 Python：`/mnt/d/01work/agent/wsl-env/.venv/bin/python`（带 numpy 和 torch）。一律加 `-B`，不写字节码缓存。
- 旧入口（`scripts/*/run-ame-dialect.sh`、`validate-*.py`、`run-output.sh`）一个都不调用、一个都不改：它们会写 `outputs/`、`trajectory/`
  和共享的 `latest/`。新入口把所有产物写进 `runs/`。
- 历史复现只读 `kernels/<算子>/<算子>.mlir`、`kernels/<算子>/gem5_driver.c`、`scripts/<算子>/cases.json`，
  交叉核对只读加载 `scripts/pre_big_fuse/check-results.py` 和 `scripts/pre_split_mixes/validate-pre-split.py`。
- 运行时不访问 `ame-work`。

## 复跑

在仓库根目录执行。

```bash
PY=/mnt/d/01work/agent/wsl-env/.venv/bin/python
S=experiments/mhc_mult_token_block/scripts
E=experiments/mhc_mult_token_block

# 历史复现（逐组 ticks 必须与历史记录一致）
$PY -B $S/history.py --operator pre_split_mixes
$PY -B $S/history.py --operator pre_big_fuse

# 评测一个候选（结果写 results/<算子>/m<M>/<标签>.json）
$PY -B $S/evaluate.py --operator pre_split_mixes --m 8 --block 4 --label b4 \
    --mlir $E/operators/pre_split_mixes/m8/candidates/pre_split_mixes.m8.b4.mlir

# 用保存下来的文件复跑四组最快版，并逐组核对
bash $E/results/pre_split_mixes/m4/rerun.sh
bash $E/results/pre_split_mixes/m8/rerun.sh
bash $E/results/pre_big_fuse/m4/rerun.sh
bash $E/results/pre_big_fuse/m8/rerun.sh

# 负对照（必须全部 detected）
$PY -B $S/mutation_check.py

# 指令流归因（按需用 --keep-trace 生成 runs/<算子>/m<M>/trace-b<B>/ 下的跟踪；尾块探针不属于冻结用例）
$PY -B $S/trace_compare.py

# 重新生成报告
$PY -B $S/summarize.py
```

`results/<算子>/m<M>/fastest.json` 记录本组最快通过版是哪个 B、领先多少，以及复跑核对的结果。
每个用例的运行目录（`runs/<算子>/m<M>/<标签>/<用例>/`）保存实际命令、各阶段退出码和日志、反汇编、
gem5 结果和输出的十六进制位模式；评测 JSON 里记录候选 sha256、逐组校验结果、ticks、指令数和跨界取指数。

## 约束

- 本实验的写入根目录只有 `experiments/mhc_mult_token_block/`。
- 组内只改 token 分块及其行映射、子块和尾块控制；分片累加顺序、归约实现、指数和倒数算法、scale/bias 复用策略、
  直接访存策略与本组 B=1 基线相同。详见 `HINTS.md`。
- M=8 是按 TileKernels 固定提交 `36d9e45d` 同一数学定义扩展的实现；上游只保证和测试 M=4。
