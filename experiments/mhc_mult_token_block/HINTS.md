# HINTS — `mhc_mult` × token 分块实验

来源：用户本轮指令（`/ako4all` 的参数）和两版计划的修订意见。本文件只收录行为约束。

## 写入与隔离

- 本轮唯一的工程内写入根目录是 `experiments/mhc_mult_token_block/`。
- 不调用、不修改旧 runner（`scripts/*/run-ame-dialect.sh`、`scripts/*/validate-*.py`、`scripts/ame-dialect/run-output.sh`）。它们会写 `outputs/`、`trajectory/` 和共享的 `latest/`。
- 保留已有实验成果；运行时独立于 `ame-work`。
- 不读取、不复制 `kernels/pre_split_mixes/*.reuse-tiles.mlir`、`kernels/pre_big_fuse/*.reuse-tiles.mlir` 及其派生产物。
- 不批量暂存（不用 `git add -A` 或 `git add .`），不推送，不切换分支，不改 git 配置。
- Python 一律带 `-B`，并设置 `PYTHONDONTWRITEBYTECODE=1`。

## 固定项

- 编译器、gem5 Atomic SE 配置（`run-se.py` 只做旧脚本里的同一处 sed）、计时区间（C wrapper 入口到返回 `main` 后第一条指令）、FP32 物理 4×4 AME tile。
- `pre_big_fuse`：三个 epsilon 为 `1e-6`，post 乘数为 2，`sinkhorn_repeat=10`（首轮行 softmax 加 epsilon、第一次列归一化，再做 9 轮行列归一化），epsilon 位置不变。
- FP32 沿用原容差；`layer_input` 做 BF16 原始位校验。

## 候选约束

- 四个 B=1 基线由 Claude Code 做基线适配；十二个分块候选由 AKO4ALL 生成。
- 每个「算子 × M」组内只改变 token 分块及其行映射、子块和尾块控制。
- 保持分片累加顺序、归约实现、指数和倒数算法、scale/bias 复用策略、直接访存策略一致。
- 不以历史最终优化版替换任何候选；不只给 B=8 叠加额外的算术或访存优化。
- pre/post：tile 行对应 token、列对应通道。M=8 的八列分两个四列块。B=8 的八行分两个四行子块。
- 同一个 M 下，四个 B 共用同一种 `comb` 实现。
- 用例冻结后才计分。

## 评测纪律

- 正式评测永远不被离线预检查拦截；离线编译检查只作诊断。
- 每个可运行候选都做完整用例评测。失败如实记录阶段、用例和实际完成数。
- 每个候选记录父版本、负责方和实际改动。评测 → 记录 → 定点提交，三步之间不做别的分析。
- 数字从保存的 JSON 生成，不手抄。
