"""pre_split_mixes 在本轮实验里的运行规格：用例、输入、参考、驱动宏、输出解码和 MutaKernel 判据。"""
from __future__ import annotations

import importlib.util

import numpy as np

from common import OPERATORS, read_json, sha256_file

HERE = OPERATORS / "pre_split_mixes"
NAME = "pre_split_mixes"
OUTPUTS = ("pre", "post", "comb")
CASES = HERE / "cases" / "cases.json"
FROZEN = HERE / "cases" / "FROZEN.json"

_module = importlib.util.spec_from_file_location("exp_reference_pre_split_mixes", HERE / "reference" / "reference.py")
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
    return [("AME_TOKENS", case["tokens"]), ("AME_INPUT_PROFILE", case["xprofile"]), ("AME_MHC_MULT", m)]


def driver_header(case, m):
    """input-values.h：与旧脚本相同的十六进制 FP32 字面量。"""
    lines = []
    for values, macro in ((case["mhc_scale"], "AME_SCALE_VALUES"), (case["mhc_base"], "AME_BASE_VALUES")):
        literals = ", ".join(float(v).hex() + "f" for v in values)
        lines.append(f"#define {macro} {{{literals}}}")
    return "\n".join(lines) + "\n"


def output_spec(case, m):
    tokens = case["tokens"]
    return [("pre", tokens, m, 8), ("post", tokens, m, 8), ("comb", tokens, m * m, 8)]


def inputs(case, m):
    return reference.inputs(case, m)


def expected(case, m):
    return reference.reference(case, m)


def validate(case, m, data, actual):
    """MutaKernel validate_pair：参考是本文件的 CPU 参考，判据沿用原 validate-pre-split.py。"""
    import torch

    from common import load_validation
    v = load_validation()
    args = tuple(torch.from_numpy(np.ascontiguousarray(array)) for array in
                 (data["x"], reference.column_scale(data["scales"], m), data["bias"]))

    def cpu_reference(x, column, bias):
        scales = np.array([column[0], column[m], column[2 * m]], dtype=np.float32)
        out = reference.compute(x.numpy(), scales, bias.numpy(), m)
        return {name: torch.from_numpy(out[name].copy()) for name in OUTPUTS}

    observed = {name: torch.from_numpy(np.ascontiguousarray(actual[name], dtype=np.float32)) for name in OUTPUTS}
    result = v.validate_pair(
        cpu_reference, lambda *_: observed, args=args,
        execution_config=v.ExecutionConfig(include_cuda_rng=False, synchronize_cuda_timing=False))
    summary = result.to_dict()
    return {
        "status": result.status.value, "reason": result.reason,
        "oracle": summary["oracle"], "errors": summary["errors"],
        "max_abs_error": {name: float(np.max(np.abs(expected_values.astype(np.float64) - observed[name].numpy().astype(np.float64))))
                          for name, expected_values in reference.reference(case, m).items()},
        "nonfinite_outputs": int(sum(np.count_nonzero(~np.isfinite(actual[name])) for name in OUTPUTS)),
    }
