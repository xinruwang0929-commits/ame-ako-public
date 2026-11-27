"""pre_split_mixes 的输入生成规则和独立 CPU 参考。

按固定提交 36d9e45d 的 _mhc_pre_split_mixes_fwd 的数学定义，用 numpy float32 逐步计算：
每一步的结果都舍入到 FP32，指数用双精度 math.exp 后舍入到 FP32，不复用内核的 expf 实现。
"""
from __future__ import annotations

import math

import numpy as np

PRE_EPS = np.float32(1e-6)
POST_MULT = np.float32(2.0)
# x 分布：((r*a + c*b) % p - k) / d，d 为 None 时乘 4。与历史驱动的 profile 0/1/2 相同。
X_RULES = {0: (13, 3, 29, 14, 8.0), 1: (7, 11, 31, 15, 16.0), 2: (17, 5, 23, 11, None)}


def widths(m):
    return {"m": m, "m2": m * m, "w": m * m + 2 * m}


def column_scale(scales, m):
    """scale 按列展开：pre 段 M 列、post 段 M 列、comb 段 M² 列。"""
    return np.repeat(np.asarray(scales, dtype=np.float32), [m, m, m * m])


def exp32(values):
    """双精度指数，舍入到 FP32。"""
    return np.exp(np.asarray(values, dtype=np.float64)).astype(np.float32)


def sigmoid32(z):
    one = np.float32(1.0)
    return (one / (one + exp32(-z))).astype(np.float32)


def inputs(case, m):
    """与 M 参数化驱动相同的输入。"""
    w = widths(m)["w"]
    tokens = case["tokens"]
    a, b, period, shift, divisor = X_RULES[case["xprofile"]]
    rows = np.arange(tokens, dtype=np.int64)[:, None]
    cols = np.arange(w, dtype=np.int64)[None, :]
    values = (rows * a + cols * b) % period - shift
    x = (values / divisor).astype(np.float32) if divisor else (values * 4).astype(np.float32)
    return {
        "x": x,
        "scales": np.asarray(case["mhc_scale"], dtype=np.float32),
        "bias": np.asarray(case["mhc_base"], dtype=np.float32),
    }


def compute(x, scales, bias, m):
    column = column_scale(scales, m)
    product = (np.asarray(x, dtype=np.float32) * column).astype(np.float32)
    z = (product + np.asarray(bias, dtype=np.float32)).astype(np.float32)
    sigmoid = sigmoid32(z[:, : 2 * m])
    return {
        "pre": (sigmoid[:, :m] + PRE_EPS).astype(np.float32),
        "post": (sigmoid[:, m:] * POST_MULT).astype(np.float32),
        "comb": np.ascontiguousarray(z[:, 2 * m:]),
    }


def reference(case, m):
    data = inputs(case, m)
    return compute(data["x"], data["scales"], data["bias"], m)
