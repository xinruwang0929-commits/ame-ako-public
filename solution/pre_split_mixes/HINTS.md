# Hints

## 任务与范围（来源：用户 2026-11-24 的指令）

- 优化对象是 `pre_split_mixes`。唯一源码起点是 `kernels/pre_split_mixes/pre_split_mixes.mlir`，原文件保留不动。
- 不读取、不复制仓库里已有的人工复用版来生成候选：`kernels/pre_split_mixes/pre_split_mixes.reuse-tiles.mlir` 及其产物目录 `outputs/pre_split_mixes/comparison/reuse-tiles/`。
- 只在当前实验目录修改候选 MLIR 和记录结果。不访问原工程。不批量暂存（不用 `git add -A` / `git add .`），不推送。
- 保持不变：算子接口、输入输出语义、编译器、gem5 配置、计时区间、测试用例、MutaKernel 正确性判据。

## 评测契约（用户提供的评测，不增减任何参数）

- 每个候选都跑完 `scripts/pre_split_mixes/cases.json` 的十组固定用例，命令固定为：
  `/mnt/d/01work/agent/wsl-env/.venv/bin/python scripts/pre_split_mixes/validate-pre-split.py --candidate solution/<候选文件>.mlir`
- 排名门槛：退出码为 0、十组 MutaKernel 全部通过、输出 `CORRECT=True`。候选无法编译、仿真或通过校验时，记录具体原因和失败用例。
- 每次运行后立即记录各组 `kernel_ticks` 和总和，因为下一次评测会刷新 `outputs/pre_split_mixes/comparison/suite.json`。
- 按总 ticks 从低到高排序，同时报告每组相对原始版的变化，标出任何单组退步。
- 参考值：最近一次原始版的合计为 222,512,000 ticks。复跑结果不同时，先说明逐组差异并核对原因，再开始比较。

## 实验设计

- 从原始版独立构建四种方案，每种保留一份 MLIR：
  1. 原始 2-token 分块（基线）。
  2. 2-token 分块加 tile 复用。
  3. 4-token 分块，保持原来的 tile 存取策略。
  4. 4-token 分块加 tile 复用。
- 一次只改变一个因素，便于判断收益来自分块还是 tile 复用。
- 检查 4-token 方案在只剩 1、2、3 个 token 时是否仍然正确；检查 tile 复用是否满足类型、布局和寄存器生命周期约束。
- 四种方案比较完成后，可以从最快的通过版再试最多两次有明确依据的局部改动，每次仍跑完十组。
- 最后把已测试候选中总 ticks 最低且全部通过的版本保存为 `solution/pre_split_mixes/pre_split_mixes.mlir`，并对这个最终文件再跑一次完整评测。

## AKO4ALL 在本任务中的对应

- 没有 GPU kernel，`ncu` 不适用。profile 的来源是反汇编（`kernel.dis`）和 gem5 的 `exec.log` 指令流。
- 分支沿用用户已建好的 `opt/case-a`，不另建分支。
- 提交时只暂存明确列出的路径：`solution/`、`ITERATIONS.md`、`HINTS.md`、`scripts/pre_split_mixes/bench.sh`、本次迭代的 `trajectory/` 目录。
- `build/`、`outputs/`、`references/`、`kernels/`、`external/`、`scripts/` 下用户自己的文件都不暂存。
