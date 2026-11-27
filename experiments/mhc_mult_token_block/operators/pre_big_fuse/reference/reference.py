"""pre_big_fuse 的输入生成规则和独立 CPU 参考。

按固定提交 36d9e45d 的 _mhc_pre_big_fuse 的数学定义，用 numpy float32 逐步计算：
每一步的结果都舍入到 FP32，指数用双精度 exp 后舍入到 FP32，不复用内核的 expf 实现。
Sinkhorn 轮数口径（sinkhorn_repeat = 10）：首轮行 softmax 后加 epsilon，第一次列归一化，
再做 9 轮行列归一化。
"""
from __future__ import annotations

import numpy as np

RMS_EPS = np.float32(1e-6)
PRE_EPS = np.float32(1e-6)
SINKHORN_EPS = np.float32(1e-6)
POST_MULT = np.float32(2.0)
SINKHORN_REPEAT = 10
SCALES = ((0.5, -0.75, 1.25), (0.0, 1.5, -0.5), (-1.25, 0.0, 2.0))


def widths(m):
    return {"m": m, "m2": m * m, "w": m * m + 2 * m}


def exp32(values):
    return np.exp(np.asarray(values, dtype=np.float64)).astype(np.float32)


def sigmoid32(z):
    one = np.float32(1.0)
    return (one / (one + exp32(-z))).astype(np.float32)


def bf16_bits(values):
    """FP32 → BF16 原始位，舍入到最近且偶数优先（与现有宿主参考相同的公式）。"""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + np.uint64(0x7FFF) + ((bits >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype(np.uint32)


def bias_values(profile, m, quadrant):
    """与 M 参数化驱动相同的 bias 公式。"""
    w = widths(m)["w"]
    j = np.arange(w, dtype=np.int64)
    if profile == 0:
        bias = ((j % 9 - 4) / 16.0).astype(np.float32)
    else:
        bias = (((j * (profile + 4) + profile) % 23 - 11) / 8.0).astype(np.float32)
    if quadrant:
        row, col = np.divmod(j - 2 * m, m)
        offset = np.where(row < m // 2, 2.0, -2.0) + np.where(col < m // 2, 1.0, -1.0)
        offset = np.where(j >= 2 * m, offset, 0.0)
        bias = (bias + np.asarray(offset, dtype=np.float32)).astype(np.float32)
    return bias


def inputs(case, m):
    """与 M 参数化驱动相同的输入：mul、sq、scale、bias、residual（BF16 位）。"""
    splits, tokens, hidden = case["splits"], case["tokens"], case["hidden"]
    w = widths(m)["w"]
    s = np.arange(splits, dtype=np.int64)[:, None, None]
    t = np.arange(tokens, dtype=np.int64)[None, :, None]
    j = np.arange(w, dtype=np.int64)[None, None, :]
    mul = (((s * 5 + t * 13 + j * 3) % 29 - 14) / 32.0).astype(np.float32)

    t2 = np.arange(tokens, dtype=np.int64)[:, None, None]
    k = np.arange(m, dtype=np.int64)[None, :, None]
    h = np.arange(hidden, dtype=np.int64)[None, None, :]
    value = ((t2 * 7 + k * 5 + h * 3) % 23 - 11).astype(np.float32) / np.float32(16.0)
    residual = (value.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    owner = (k * hidden + h) % splits
    square = (value * value).astype(np.float32)
    sq = np.zeros((splits, tokens), dtype=np.float32)
    for split in range(splits):
        sq[split] = (square * (owner == split)).sum(axis=(1, 2)).astype(np.float32)

    scale = np.asarray(SCALES[case["profile"]], dtype=np.float32)
    return {"mul": mul, "sq": sq, "scale": scale,
            "bias": bias_values(case["profile"], m, case.get("quadrant", False)), "residual": residual}


def _normalize(cm, rows, eps):
    """一行（或一列）一列地先求和再更新，与 MLIR 的 normalize_axis 相同的顺序。"""
    size = cm.shape[0]
    for index in range(size):
        coordinates = [(index, other) if rows else (other, index) for other in range(size)]
        total = np.float32(0.0)
        for r, c in coordinates:
            total = np.float32(total + cm[r, c])
        divisor = np.float32(total + eps)
        for r, c in coordinates:
            cm[r, c] = np.float32(cm[r, c] / divisor)


def comb_token(affine, m):
    """一个 token 的 comb：首轮行 softmax 加 epsilon，第一次列归一化，再做 9 轮行列归一化。"""
    cm = affine[2 * m:].reshape(m, m).copy()
    for r in range(m):
        row = cm[r]
        top = np.float32(row[0])
        for c in range(1, m):
            top = np.float32(max(top, row[c]))
        e = exp32((row - top).astype(np.float32))
        total = np.float32(0.0)
        for c in range(m):
            total = np.float32(total + e[c])
        for c in range(m):
            cm[r, c] = np.float32(np.float32(e[c] / total) + SINKHORN_EPS)
    _normalize(cm, False, SINKHORN_EPS)
    for _ in range(SINKHORN_REPEAT - 1):
        _normalize(cm, True, SINKHORN_EPS)
        _normalize(cm, False, SINKHORN_EPS)
    return cm.reshape(-1)


def compute(mul, sq, scale, bias, residual):
    splits, tokens, w = mul.shape
    m = round((np.sqrt(4 * w + 4) - 2) / 2)
    hidden = residual.shape[2]
    count = np.float32(m * hidden)
    post = np.zeros((tokens, m), dtype=np.float32)
    comb = np.zeros((tokens, m * m), dtype=np.float32)
    layer = np.zeros((tokens, hidden), dtype=np.uint16)
    scale_column = np.repeat(scale, [m, m, m * m]).astype(np.float32)
    for t in range(tokens):
        total = np.float32(0.0)
        for s in range(splits):
            total = np.float32(total + sq[s, t])
        mean = np.float32(total / count)
        rms = np.float32(np.float32(1.0) / np.float32(np.sqrt(np.float32(mean + RMS_EPS), dtype=np.float32)))
        affine = np.zeros(w, dtype=np.float32)
        for j in range(w):
            total = np.float32(0.0)
            for s in range(splits):
                total = np.float32(total + mul[s, t, j])
            value = np.float32(total * rms)
            affine[j] = np.float32(np.float32(value * scale_column[j]) + bias[j])
        sigmoid = sigmoid32(affine[: 2 * m])
        pre = (sigmoid[:m] + PRE_EPS).astype(np.float32)
        post[t] = (sigmoid[m:] * POST_MULT).astype(np.float32)
        comb[t] = comb_token(affine, m)
        for h in range(hidden):
            total = np.float32(0.0)
            for k in range(m):
                low = np.uint32(residual[t, k, h]) << np.uint32(16)
                value = low.view(np.float32)
                total = np.float32(total + np.float32(pre[k] * value))
            layer[t, h] = np.uint16(bf16_bits(total))
    return {"post_mix": post, "comb_mix": comb, "layer_input": layer.astype(np.uint32)}


def reference(case, m):
    data = inputs(case, m)
    return compute(data["mul"], data["sq"], data["scale"], data["bias"], data["residual"])
