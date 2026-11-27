"""pre_big_fuse 在本轮实验里的运行规格：用例、输入、参考、驱动宏、输出解码和 MutaKernel 判据。"""
from __future__ import annotations

import importlib.util

import numpy as np

from common import OPERATORS, read_json, sha256_file

HERE = OPERATORS / "pre_big_fuse"
NAME = "pre_big_fuse"
OUTPUTS = ("post_mix", "comb_mix", "layer_input")
CASES = HERE / "cases" / "cases.json"
FROZEN = HERE / "cases" / "FROZEN.json"
FP32_RTOL, FP32_ATOL = 2e-6, 2e-7

_module = importlib.util.spec_from_file_location("exp_reference_pre_big_fuse", HERE / "reference" / "reference.py")
reference = importlib.util.module_from_spec(_module)
_module.loader.exec_module(reference)


def cases(m):
    return read_json(CASES)["cases"][f"m{m}"]


def freeze():
    """用例是否已冻结（sha256 与 FROZEN.json 一致）。"""
    digest = sha256_file(CASES)
    return {"cases_sha256": digest, "frozen": FROZEN.is_file() and read_json(FROZEN)["cases_sha256"] == digest}


def driver():
    return HERE / "harness" / "gem5_driver.c"


def driver_defines(case, m):
    return [("BIG_FUSE_SPLITS", case["splits"]), ("BIG_FUSE_TOKENS", case["tokens"]),
            ("BIG_FUSE_HIDDEN", case["hidden"]), ("BIG_FUSE_PROFILE", case["profile"]),
            ("BIG_FUSE_MHC_MULT", m), ("BIG_FUSE_QUADRANT", 1 if case.get("quadrant") else 0)]


def driver_header(case, m):
    return None


def output_spec(case, m):
    tokens, hidden = case["tokens"], case["hidden"]
    return [("post_mix", tokens, m, 8), ("comb_mix", tokens, m * m, 8), ("layer_input", tokens, hidden, 4)]


def inputs(case, m):
    return reference.inputs(case, m)


def expected(case, m):
    return reference.reference(case, m)


def validate(case, m, data, actual):
    """MutaKernel compare_outputs：FP32 容差 2e-6 / 2e-7，layer_input 按 BF16 原始位精确比较。"""
    import torch

    from common import load_validation
    v = load_validation()
    oracle = v.OracleConfig(dtype_tolerances={torch.float32: v.Tolerance(rtol=FP32_RTOL, atol=FP32_ATOL)},
                            equal_nan=False)
    want = reference.compute(data["mul"], data["sq"], data["scale"], data["bias"], data["residual"])
    expected_tensors = {
        "post_mix": torch.from_numpy(want["post_mix"]),
        "comb_mix": torch.from_numpy(want["comb_mix"]),
        "layer_input": torch.from_numpy(want["layer_input"].astype(np.int32)),
    }
    observed = {
        "post_mix": torch.from_numpy(np.ascontiguousarray(actual["post_mix"], dtype=np.float32)),
        "comb_mix": torch.from_numpy(np.ascontiguousarray(actual["comb_mix"], dtype=np.float32)),
        "layer_input": torch.from_numpy(np.ascontiguousarray(actual["layer_input"], dtype=np.int32)),
    }
    result = v.compare_outputs(expected_tensors, observed, oracle)
    mismatches = result.mismatches
    return {
        "status": result.status.value, "reason": result.reason,
        "oracle": {"status": result.status.value, "compared_leaves": result.compared_leaves,
                   "mismatches": [{"path": m.path, "kind": m.kind, "message": m.message,
                                   "reference": m.reference, "candidate": m.candidate} for m in mismatches]},
        "max_abs_error": {name: float(np.max(np.abs(want[name].astype(np.float64) - observed[name].numpy().astype(np.float64))))
                          for name in ("post_mix", "comb_mix")},
        "layer_bit_mismatches": int(np.count_nonzero(want["layer_input"].astype(np.int32) != observed["layer_input"].numpy())),
        "nonfinite_outputs": int(np.count_nonzero(~np.isfinite(observed["post_mix"].numpy()))
                                 + np.count_nonzero(~np.isfinite(observed["comb_mix"].numpy()))
                                 + np.count_nonzero((observed["layer_input"].numpy() & 0x7C00) == 0x7C00)),
    }
