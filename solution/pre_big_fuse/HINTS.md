# Hints

## 任务与范围（来源：用户 2026-11-26 的两条指令，以及同日批准的第 2 版计划）

- 优化对象是 `pre_big_fuse`。唯一源码起点是 `kernels/pre_big_fuse/pre_big_fuse.mlir`，与 `solution/pre_big_fuse/pre_big_fuse.base.mlir` 逐字节一致，两个文件都保留不动。
- 不读取、不复制仓库里已有的人工复用版：`kernels/pre_big_fuse/pre_big_fuse.reuse-tiles.mlir` 及其派生产物。
- 不访问 `ame-work`。不修改原始 MLIR 和评测脚本（`scripts/pre_big_fuse/` 下已有文件、`scripts/compare-ame-tiles.py`、`scripts/ame-dialect/`）。
- 分支沿用 `opt/pre-big-fuse`，不切换、不 stash。不批量暂存（不用 `git add -A` / `git add .`），不推送。
- 保持不变：算子接口、输入输出语义、`mhc_mult=4`、4×4 FP32 AME tile、三个 eps=1e-6、post 倍数 2、Sinkhorn 10 轮、编译器、gem5 配置、计时区间、测试用例、MutaKernel 判据（FP32 rtol=2e-6 / atol=2e-7，BF16 原始位精确）。

## 评测契约（用户提供的评测，不增减任何参数）

- 每个正式候选都跑完 `scripts/pre_big_fuse/cases.json` 的八组固定用例，命令固定为：
  `/mnt/d/01work/agent/wsl-env/.venv/bin/python scripts/pre_big_fuse/validate-pre-big-fuse.py --candidate solution/pre_big_fuse/<候选文件>.mlir`
- 包装脚本 `scripts/pre_big_fuse/bench.sh <label> <candidate.mlir> [父版本 suite.json] [父版本标签]` 只执行上面这条命令，并把输出、`suite.json`、候选和 `kernel.dis` 存到 `trajectory/pre_big_fuse/<时间戳>_<label>/`。下一次评测会刷新 `outputs/pre_big_fuse/comparison/suite.json`，所以每轮结束立即保存。
- 排名门槛：退出码为 0、八组 MutaKernel 全部通过、输出 `CORRECT=True`。按八组合计 `kernel_ticks` 从低到高排名。
- 每轮写明父版本，并报告相对父版本和相对原始基线的逐组与合计 `kernel_ticks`，标出两种对比下的单组退步。
- 编译或仿真失败的候选：记录失败阶段、失败用例和实际完成组数，不计入排名，不自动重试。
- 离线预检（编译检查、数值仿真、单组试跑）只作诊断，不决定是否评测，不用于更换候选或按 ticks 筛选变体。
- 参考值：原始版逐组为 original 57,158,000；minimum 17,514,000；two-tokens-hidden-tail 35,955,000；four-tokens-hidden-aligned 78,592,000；five-tokens-zero-pre-scale 92,564,000；six-tokens-zero-post-scale 117,250,000；seven-tokens-hidden-tail 132,291,000；eight-tokens-multiple-blocks 166,887,000；合计 698,211,000。复跑不一致时先停下报告差异。

## 实验设计（一次只改一个因素）

1. 2-token 和 4-token 分块：都从原始基线独立派生，tile 复用和访存策略与原始版一致。`pre`/`post` 把不同 token 放到 tile 的不同行；`comb` 每个 token 仍是自己的 4×4 矩阵和自己的行列归一化。检查余下 1、2、3 个 token 的边界。
2. tile 复用：在通过且合计最低的分块版上，把不随 token 改变的 scale/bias tile 移出 token 循环；保留每个 token 自己的 RMS、分片归约和中间结果；检查 tile 生命周期、寄存器溢出和小输入是否退步。
3. 重载与打包优化：去掉可省的临时写回、重载和标量打包开销。
4. 直接访存：先核对地址、memref 偏移、步长、对齐和边界，只在能证明合法的路径上启用，其余路径保留带边界检查的实现。
5. 后续试验最多两项，按指令跟踪选：Sinkhorn 第 2–10 轮上 tile；首轮 softmax 和 `post` 的 sigmoid 用 tile 上的 exp2/倒数。保持归一化顺序、轮数和 epsilon 位置；`layer_input` 的 BF16 位模式逐位不变。
6. 最后把合计最低且全通过的版本保存为 `solution/pre_big_fuse/pre_big_fuse.mlir`，并对这个最终文件再完整跑一次八组。

## 入口的静态锚点（规划时读脚本确认的事实）

`scripts/pre_big_fuse/run-ame-dialect.sh` 在仿真和校验之后调用 `annotate-artifacts.py`。它要求本次产物里存在下列锚点，缺少时脚本以非零退出，整条流水线按失败处理：

- `01_ame_lowered.mlir`：`func.func private @normalize_axis`、`func.call @normalize_axis`、`math.exp`、`llvm.intr.sqrt`、`arith.extui` 的 i16 扩展，以及 ame.acquire / msettyp / mls.rm / mmul.ew / madd.ew / mss.rm / ame.release 的 intrinsic 调用。
- `02_llvm.mlir` 和 `kernel.ll`：对应的 `expf`、`normalize_axis`（`define void`）、`llvm.sqrt.f32`、`zext i16` 声明与调用。
- `kernel.dis`：`fsqrt.s` 和 `<expf>`。

候选只能靠真实执行的路径保留这些锚点（首轮的列归一化继续由 `normalize_axis` 完成，`pre` 的 sigmoid 继续用 `expf`）。禁止添加没有实际用途的调用来通过检查。

## AKO4ALL 在本任务中的对应

- 没有 GPU kernel，`ncu` 不适用。profile 的来源是反汇编（`kernel.dis`）和 gem5 的 `exec.log` 指令流。
- 成本模型：`kernel_ticks = 1000 × (执行指令数 + 地址 ≡ 2 (mod 4) 的 4 字节指令数)`，访存、浮点除法和 AME 指令不额外计延迟。
- 每轮固定动作：评测 → 在 `solution/pre_big_fuse/ITERATIONS.md` 追加记录 → 提交，三步之间不做别的分析。
- 提交时只暂存明确列出的路径：本轮的候选 `.mlir`、`solution/pre_big_fuse/ITERATIONS.md`、本轮的 `trajectory/pre_big_fuse/<…>/`，以及首次的 `solution/pre_big_fuse/HINTS.md` 和 `scripts/pre_big_fuse/bench.sh`。
- `build/`、`outputs/`、`references/`、`kernels/`、`external/`、`scripts/` 下用户自己的文件都不暂存。
