# M=8 语义核对：`pre_split_mixes` 与 `pre_big_fuse`

本文件记录两个算子在 `mhc_mult`（下文记 M）= 4 和 8 时的形状、索引、dtype、输出和数值定义，
并说明 M=8 的上游依据。核对方式是只读比对源码，没有运行上游代码。

## 1. 依据

| 来源 | 位置 |
|---|---|
| 上游语义依据（固定提交） | <https://github.com/deepseek-ai/TileKernels/tree/36d9e45d38e204ebb87e6f6e833821eee0482fe5> |
| 本地副本（阅读入口） | `/home/wangxinru/tilelang-riscv-official-trace/src/3rdparty/TileKernels/` |
| 本地 RISC-V 移植测试（不属于固定提交） | `/home/wangxinru/tilelang-riscv-official-trace/src/testing/python/riscv/TileKernels/` |
| 现有驱动和 MLIR | `kernels/pre_split_mixes/`、`kernels/pre_big_fuse/` |

本地副本 README 写的是 "pinned to `36d9e45d` with no local source changes"。固定提交的文本是规划时用网页读取工具逐个取回的，
共 11 个 mhc 相关文件；`api.github.com` 从本机访问失败，所以没能列出固定提交的完整文件树。

本地文件的 sha256：

| 文件 | sha256 |
|---|---|
| `tile_kernels/mhc/pre_big_fuse_kernel.py` | `003f02deb9c0bbce0fbb40548ce094da50ae5f05c87f829f4bda505ef06ea24d` |
| `tile_kernels/mhc/pre_split_mixes_kernel.py` | `99d3c1207629c13d0c343d6cdcd76259de392062d168324907550f09efd74f53` |
| `tile_kernels/mhc/norm_fn_kernel.py` | `bd6a212acd1d3f07c21260d82f271dacd68d3bb77eaf17ab22069698d166e4c2` |
| `tile_kernels/modeling/mhc/functional.py` | `1acd70122f4585ccacbd3c8449b9df6457408088138ac1cc743ffa0b43fb53fb` |
| `tile_kernels/modeling/mhc/ops/pre_big_fuse.py` | `f2fd0ad784c99c6fa195871d56645192326ea499c337361884bc2b0883d8bb58` |
| `tile_kernels/modeling/mhc/ops/pre_split_mixes.py` | `cbc53a7c66e313980308616902a56d06e33bf3f169f3a9b9072abee94aa4bba2` |
| `tile_kernels/torch/mhc.py` | `47253aed2405b60a6bf055239441f18f3587a94cb7aad7ee5a4246c245436171` |
| `tests/mhc/test_pre_big_fuse.py` | `7654a9f547e05ae68320f73d1186bb473fc65e0b91589ac74bee96ab18c230cb` |
| `tests/mhc/test_pre_split_mixes.py` | `03e5cb1a9a3ce1c48060bc9681597b8d0064b5c456b95824e842954418a8b29a` |
| `tests/mhc/test_sinkhorn.py` | `0db96f89ec14f5b93005a3568cc4d5ad8548325ea96cb96deb4fe796daf2809a` |
| `tests/mhc/test_expand.py` | `798a718fea29abde9cc1bdaf12ab8473d8fe792ac6a85ade246b5f79e06512b9` |
| RISC-V 移植 `test_pre_big_fuse_kernel.py` | `1fe686dfebfacb123a4a9b40d1d6d9f9c2ea4dc84ba817d0be4fc4f7d7457ddd` |
| RISC-V 移植 `test_pre_split_mixes_kernel.py` | `b77a3dffc4398eeddbd4f99375bace0ab3514516dd8651d0b21e12743bd2f711` |

## 2. 本地文件与固定提交的差异

| 文件 | 代码 | 差异 |
|---|---|---|
| `pre_big_fuse_kernel.py` | 逐行一致（去掉注释和空行后各 100 行） | 本地多 42 处中文注释；固定提交在第一次列归一化前有一行独立注释 `# comb = comb / (comb.sum(-2) + eps)`，本地没有 |
| `pre_split_mixes_kernel.py` | 逐行一致（各 130 行） | 只有注释不同：本地把反向内核里三行英文分段注释换成中文，并加了 55 处中文注释 |

比对方法：去掉 `#` 之后的注释和空行，再逐行比较。其余文件逐篇对读了固定提交文本和本地文件：
`tests/mhc/` 下四个测试、`functional.py`、`ops/pre_big_fuse.py`、`ops/pre_split_mixes.py`、`torch/mhc.py` 的参数化取值、默认值、
docstring、断言和调用处一致；`norm_fn_kernel.py` 核对了第 4 节引用的几行，一致。

结论：没有语义差异。本实验一律以固定提交为上游语义依据。

## 3. 固定提交如何用 `mhc_mult` 参数化

### 3.1 `pre_split_mixes_kernel.py`

入口是 `_mhc_pre_split_mixes_fwd(mhc_mult, mhc_post_mult_value, mhc_pre_eps, token_block_size, dtype)`。

| 项 | 源码 | M=4 | M=8 |
|---|---|---|---|
| 宽度 | `mhc_mult2 = mhc_mult * mhc_mult`；`mhc_mult3 = mhc_mult * 2 + mhc_mult2` | 16；24 | 64；80 |
| 输入形状 | `input_mixes (num_tokens, mhc_mult3)`、`mhc_scale (3,)`、`mhc_base (mhc_mult3,)` | N×24、3、24 | N×80、3、80 |
| 输出形状 | `pre_layer_mix`、`post_layer_mix` 各 `(num_tokens, mhc_mult)`；`comb_res_mix (num_tokens, mhc_mult2)` | N×4、N×4、N×16 | N×8、N×8、N×64 |
| dtype | 全部是 `dtype`（调用处为 f32） | f32 | f32 |
| pre | `T.sigmoid(x[i, j] * mhc_scale[0] + mhc_base[j]) + mhc_pre_eps`，j < mhc_mult | 列 0–3 | 列 0–7 |
| post | `T.sigmoid(x[i, j + mhc_mult] * mhc_scale[1] + mhc_base[j + mhc_mult]) * mhc_post_mult_value` | 列 4–7 | 列 8–15 |
| comb | `x[i, j + mhc_mult * 2] * mhc_scale[2] + mhc_base[j + mhc_mult * 2]`，j < mhc_mult2；直接输出仿射结果 | 列 8–23 | 列 16–79 |
| token 分块 | `T.Kernel(T.ceildiv(num_tokens, token_block_size))`；`token_block_size` 是工厂参数 | 上游建模层固定传 32；本地 RISC-V 移植测试传 2 | 同左 |

### 3.2 `pre_big_fuse_kernel.py`

入口是 `_mhc_pre_big_fuse(hidden_size, rms_eps, mhc_pre_eps, mhc_sinkhorn_eps, mhc_post_mult_value, sinkhorn_repeat, n_splits=16, mhc_mult=4)`。

| 项 | 源码 | M=4 | M=8 |
|---|---|---|---|
| 宽度 | `mhc_mult3 = mhc_mult * (2 + mhc_mult)` | 24 | 80 |
| 输入形状 | `gemm_out_mul (n_splits, num_tokens, mhc_mult3)` f32；`gemm_out_sqrsum (n_splits, num_tokens)` f32；`mhc_scale (3,)` f32；`mhc_base (mhc_mult3,)` f32；`residual (num_tokens, mhc_mult, hidden_size)` bf16 | 分片×N×24、分片×N、3、24、N×4×H | 分片×N×80、分片×N、3、80、N×8×H |
| 输出形状 | `post_mix (num_tokens, mhc_mult)` f32；`comb_mix (num_tokens, mhc_mult * mhc_mult)` f32；`layer_input (num_tokens, hidden_size)` bf16 | N×4、N×16、N×H | N×8、N×64、N×H |
| 残差通道 | `residual` 第二维是 `mhc_mult` | 4 | 8 |
| 分片求和 | `rms[0] += gemm_out_sqrsum[i_split, pid]`；`mixes[j] += gemm_out_mul[i_split, pid, j]`，i_split 升序，j < mhc_mult3 | j 覆盖 24 列 | j 覆盖 80 列 |
| RMS 分母 | `T.rsqrt(rms[0] / (mhc_mult * hidden_size) + rms_eps)` | 4H | 8H |
| pre | `T.sigmoid(mixes[j] * mhc_scale[0] + mhc_base[j]) + mhc_pre_eps`，j < mhc_mult | 4 个 | 8 个 |
| post | `T.sigmoid(mixes[j + mhc_mult] * mhc_scale[1] + mhc_base[j + mhc_mult]) * mhc_post_mult_value` | 4 个 | 8 个 |
| comb 原值 | `cm[j, k] = mixes[j * mhc_mult + k + mhc_mult * 2] * mhc_scale[2] + mhc_base[j * mhc_mult + k + mhc_mult * 2]`，`cm` 是 `(mhc_mult, mhc_mult)` fragment，行主序 | 4×4 | 8×8 |
| Sinkhorn 归约 | `T.reduce_max(cm, row_max, dim=1)`、`T.reduce_sum(cm, row_sum, dim=1)`、`T.reduce_sum(cm, col_sum, dim=0)`；`row_max`、`row_sum`、`col_sum` 长度为 `mhc_mult` | 每次归约覆盖 4 个元素 | 每次归约覆盖 8 个元素 |
| BF16 写回 | `for i_mhc in T.serial(mhc_mult): ol[h] += pre * xl[i_mhc, h]`，再拷贝到 bf16 的 `layer_input` | 按通道顺序累加 4 项 | 按通道顺序累加 8 项 |
| token 分块 | `T.Kernel(num_tokens, threads=96)` | 每个 block 处理 1 个 token，没有 token 分块参数 | 同左 |

## 4. Sinkhorn 轮数口径

`sinkhorn_repeat = 10` 在固定提交里是：

1. 首轮行 softmax：`reduce_max(cm, row_max, dim=1)`，`exp(cm - row_max)`，`reduce_sum(cm, row_sum, dim=1)`，`cm / row_sum + eps`；
2. 第一次列归一化：`reduce_sum(cm, col_sum, dim=0)`，`cm / (col_sum + eps)`；
3. `for _ in T.serial(sinkhorn_repeat - 1)`，即 9 轮，每轮先按行 `cm / (row_sum + eps)`，再按列 `cm / (col_sum + eps)`。

合计一次行 softmax 加 19 步归一化（1 步列，加 9 轮各 2 步）。`torch/mhc.py` 的 `sinkhorn_normalize_ref` 结构相同。
现有 MLIR 原始版（`kernels/pre_big_fuse/pre_big_fuse.mlir`）也是这个结构：首轮 softmax 后调一次 `normalize_axis(columns)`，
再循环 9 次 `normalize_axis(rows)`、`normalize_axis(columns)`。

## 5. M=8 的上游证据

| 层面 | 证据 | 含义 |
|---|---|---|
| 内核定义 | 第 3 节：两个内核的形状、索引、RMS 分母、Sinkhorn 归约都由 `mhc_mult` 推出，两个内核文件里没有写死的 4 | M=8 的数学定义可以直接从源码读出 |
| 上游自述 | `functional.py` 三处 docstring："mhc_mult: number of hyper-connection heads (currently only 4 is guaranteed to work)"；默认值 `mhc_mult: int = 4` | 上游只保证 M=4 |
| 完整流水线 | `mhc_pre_big_fuse()` 先调 `_mhc_pre_norm_fn_fwd_mul(mhc_mult3, 1, mhc_hidden_size)` 生成 `gemm_out_mul`。`norm_fn_kernel.py` 的这个工厂有 `assert mhc_mult3 <= 32`，片上缓冲是 32 行，写回时 `if j < 24`。M=8 的 `mhc_mult3` 是 80 | 上游带 norm GEMM 的完整入口在 M=8 过不了断言，写回也写死了 24 列。能参数化到 M=8 的只是 `pre_big_fuse` 和 `pre_split_mixes` 的内核本体 |
| 测试 | `test_pre_big_fuse.py`、`test_pre_split_mixes.py`、`test_sinkhorn.py` 都只参数化 `mhc_mult = [4]`。M=8 只出现在 `test_expand.py`（`[2, 4, 8]`，是另一个算子） | 上游没有对这两个算子测过 M=8 |
| 编译运行实测 | 没找到。本地 RISC-V 移植测试里，`test_pre_big_fuse_kernel.py` 用 mhc=4、hidden=8、repeat=2、n_splits=1；`test_pre_split_mixes_kernel.py` 用 M=4、`token_block_size=2`；都是 `target="riscv"`。其 README 记录 10 月 28–29 日 SG2044 原生运行 48 例通过，pytest 缓存的 nodeids 含这两个测试。唯一不是 4 的取值是 `multilayer_recompute` 的 M=2（另一个算子）。本机 TileLang 缓存里没有这两个内核的编译产物 | 没找到这两个算子在 M=8 的编译运行记录 |

**定位。** M=8 有上游源码依据：两个内核按 `mhc_mult` 参数化，M=8 的定义就是同一份源码取 `mhc_mult=8`。
但上游只保证和测试 M=4，带 norm GEMM 的完整流水线在 M=8 会被断言拦住。
所以本轮的 M=8 属于"按固定提交同一数学定义、取 `mhc_mult=8` 实例化的扩展实现"，不是"复现上游已支持和测试的实现"。

本工程的两个算子以 GEMM 的结果（`mul`、`sq`）或 `x` 为输入，GEMM 在算子之外，因此不受 norm GEMM 那条限制影响。

## 6. 本实验采用的 M=4 与 M=8 语义

### 6.1 `pre_split_mixes`

| 项 | M=4 | M=8 |
|---|---|---|
| x / scale / bias | N×24 / 3 / 24，f32 | N×80 / 3 / 80，f32 |
| pre / post / comb | N×4 / N×4 / N×16，f32 | N×8 / N×8 / N×64，f32 |
| 列下标 | pre 0–3，post 4–7，comb 8–23 | pre 0–7，post 8–15，comb 16–79 |
| z | `x·scale + bias` | 同左 |
| scale 段下标（4 列一组的组号 g） | min(g, 2) | min(g // 2, 2)，等价于上游的 min(j // M, 2) |
| 4 列一组的组数 | 6 | 20（pre 2、post 2、comb 16） |
| 输出 | pre = sigmoid(z) + 1e-6；post = sigmoid(z) × 2；comb = z | 同左 |
| tile 映射 | 行对应 token，列对应通道 | 同左；8 个通道分成两个 4 列组，输出列 = (组号 mod 2) × 4 + lane |

### 6.2 `pre_big_fuse`

| 项 | M=4 | M=8 |
|---|---|---|
| mul / sq / scale / bias | 分片×N×24 / 分片×N / 3 / 24，f32 | 分片×N×80 / 分片×N / 3 / 80，f32 |
| residual | N×4×H，i16（BF16 位） | N×8×H，i16（BF16 位） |
| post / comb / layer | N×4、N×16（f32）、N×H（i16，BF16 位） | N×8、N×64（f32）、N×H（i16，BF16 位） |
| RMS | rsqrt(Σ 分片平方和 / (4H) + 1e-6) | rsqrt(Σ 分片平方和 / (8H) + 1e-6) |
| 分片求和 | 每个 j 按分片顺序从 0 累加，再乘 RMS | 同左，j 覆盖 80 列 |
| pre / post | sigmoid(z[:M]) + 1e-6；sigmoid(z[M:2M]) × 2 | M=8 |
| comb | 每个 token 一个 M×M 矩阵，行主序取 z[2M:]；第 4 节的 Sinkhorn | 8×8 |
| BF16 写回 | layer = bf16(Σ_{k<4} pre[k]·residual[k][h])，按通道顺序 | 求和覆盖 k<8，顺序不变 |
| 数值参数 | 三个 eps = 1e-6，post 乘 2，`sinkhorn_repeat=10` | 同左 |

**M=8 基线里 comb 的处理。** 8×8 的原值用四个 4×4 tile 做仿射：tile (a, b) 的元素 (r, c) 对应矩阵的 (4a + r, 4b + c)，
输入列是 `16 + (4a + r) × 8 + 4b + c`。四个 tile 的结果合并进一个 8×8 缓冲，之后的 softmax 和 Sinkhorn 都在整个 8×8 缓冲上做，
行最大值、指数和、行列归一化覆盖全部 8 个元素。同一个 M 下四个 B 共用这一实现。

## 7. 输入的 M=8 规则

- `pre_big_fuse`：`mul`、`sq`、`residual`、`scale`、`bias` 沿用现有驱动的公式，列数和通道数按 M 变化。
  bias 在 profile 0 是 `(j % 9 - 4) / 16`，其它 profile 是 `((j × (profile + 4) + profile) % 23 - 11) / 8`，j < 2M + M²。
- `pre_split_mixes`：x 沿用现有的三种分布；scale 和 bias 取历史用例的 (scale, bias) 组合。
  历史的 bias 是 24 个手写值，M=8 用"历史 24 值循环延拓"，即 `bias8[j] = bias24[j % 24]`，M=4 时逐值不变。
- 四象限用例：comb 区的 bias 加上 `(行 < M/2 ? +2.0 : -2.0) + (列 < M/2 ? +1.0 : -1.0)`。
