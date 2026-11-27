"""独立 CPU 参考的交叉核对（M=4 对现有宿主参考，M=8 对 torch 参考和历史内核输出）。

pre_split_mixes：现有参考是 scripts/pre_split_mixes/validate-pre-split.py 里的 torch 实现。
pre_big_fuse：现有参考是 scripts/pre_big_fuse/check-results.py 里的标量宿主参考，它只支持 M=4，
也没有四象限 bias。两个现有脚本都只读加载，不运行它们的 main()。

检查项：
1. vs_host（M=4）：本轮参考对现有宿主参考。历史用例全部覆盖；本轮 M=4 用例里 pre_big_fuse 的四象限用例除外。
2. vs_torch（M=4、M=8）：本轮参考对用 torch 写的同定义参考。
3. vs_kernel（M=4 历史用例）：本轮参考对历史复现跑出来的内核实际输出，用与正式评测相同的 MutaKernel 判据。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from common import OPERATORS, REPO, RESULTS, RUNS, write_json
from evaluate import decode_values, load_opspec
import pipeline

BIG_FP32 = (2e-6, 2e-7)        # pre_big_fuse 的原容差
SPLIT_FP32 = (1e-5, 1e-6)      # pre_split_mixes 的原容差


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(mine, theirs, tolerance):
    mine = np.asarray(mine, dtype=np.float32)
    theirs = np.asarray(theirs, dtype=np.float32)
    gap = np.abs(mine.astype(np.float64) - theirs.astype(np.float64))
    ok = gap <= (tolerance[1] + tolerance[0] * np.abs(theirs.astype(np.float64)))
    return {"ok": bool(ok.all()), "max_abs_error": float(gap.max()),
            "bit_identical": bool(np.array_equal(mine.view(np.uint32), theirs.view(np.uint32)))}


def same_bits(mine, theirs):
    return {"ok": bool(np.array_equal(np.asarray(mine, dtype=np.uint32), np.asarray(theirs, dtype=np.uint32)))}


def torch_split(x, scales, bias, m):
    column = torch.repeat_interleave(torch.as_tensor(scales, dtype=torch.float32), torch.tensor([m, m, m * m]))
    z = torch.as_tensor(x, dtype=torch.float32) * column + torch.as_tensor(bias, dtype=torch.float32)
    sigmoid = 1 / (1 + torch.exp(-z[:, : 2 * m]))
    return {"pre": sigmoid[:, :m] + 1e-6, "post": sigmoid[:, m:] * 2, "comb": z[:, 2 * m:]}


def torch_big(mul, sq, scale, bias, residual, m):
    """按固定提交 _mhc_pre_big_fuse 的定义用 torch 计算。"""
    splits, tokens, w = mul.shape
    hidden = residual.shape[2]
    scale_t = torch.as_tensor(scale, dtype=torch.float32)
    bias_t = torch.as_tensor(bias, dtype=torch.float32)
    mul_t = torch.as_tensor(mul, dtype=torch.float32)
    sq_t = torch.as_tensor(sq, dtype=torch.float32)
    res = (torch.as_tensor(residual, dtype=torch.int32) << 16).view(torch.float32)
    out_post, out_comb, out_layer = [], [], []
    for t in range(tokens):
        rms = torch.rsqrt(sq_t[:, t].sum() / (m * hidden) + 1e-6)
        mixes = mul_t[:, t, :].sum(0) * rms
        out_post.append(torch.sigmoid(mixes[m:2 * m] * scale_t[1] + bias_t[m:2 * m]) * 2)
        cm = (mixes[2 * m:] * scale_t[2] + bias_t[2 * m:]).reshape(m, m)
        cm = torch.softmax(cm, dim=-1) + 1e-6
        cm = cm / (cm.sum(-2, keepdim=True) + 1e-6)
        for _ in range(10 - 1):
            cm = cm / (cm.sum(-1, keepdim=True) + 1e-6)
            cm = cm / (cm.sum(-2, keepdim=True) + 1e-6)
        out_comb.append(cm.reshape(-1))
        pre = torch.sigmoid(mixes[:m] * scale_t[0] + bias_t[:m]) + 1e-6
        out_layer.append((pre.unsqueeze(-1) * res[t]).sum(0).to(torch.bfloat16).view(torch.int16).to(torch.int32).numpy())
    return {"post_mix": torch.stack(out_post).numpy(), "comb_mix": torch.stack(out_comb).numpy(),
            "layer_input": np.stack(out_layer).astype(np.uint32) & np.uint32(0xFFFF)}


def kernel_outputs(op, case_id, spec, case, m):
    """历史复现目录里的内核输出；没有则返回 None。"""
    run = RUNS / op / "history" / case_id
    if not (run / "run.log").is_file():
        return None
    spec_rows = spec.output_spec(case, m)
    words = pipeline.decode(run, spec_rows)
    return {entry[0]: decode_values(words[entry[0]], entry[3]) for entry in spec_rows}


def finish(row):
    row["ok"] = all(value for value in row["checks"].values())
    return row


def main():
    report = {}

    # ---------------- pre_split_mixes ----------------
    op = "pre_split_mixes"
    spec = load_opspec(op)
    ref = spec.reference
    legacy = load("legacy_split", "scripts/pre_split_mixes/validate-pre-split.py")

    def as_case(historical):
        return {"tokens": historical["tokens"], "xprofile": historical["profile"] if historical["profile"] in (1, 2) else 0,
                "mhc_scale": historical["mhc_scale"], "mhc_base": historical["mhc_base"]}

    rows = []
    for case in json.loads((REPO / "scripts/pre_split_mixes/cases.json").read_text()):
        mine = ref.reference(as_case(case), 4)
        x, scale, bias = legacy.inputs(case)
        theirs = legacy.reference(x, scale, bias)
        row = {"set": "historical", "id": case["id"], "m": 4, "checks": {}, "max_abs_error": {}}
        for name in mine:
            result = compare(mine[name], theirs[name].numpy(), SPLIT_FP32)
            row["checks"][f"vs_host:{name}"] = result["ok"]
            row["max_abs_error"][f"vs_host:{name}"] = result["max_abs_error"]
            row[f"bit_identical:{name}"] = result["bit_identical"]
        actual = kernel_outputs(op, case["id"], spec, as_case(case), 4)
        if actual is not None:
            verdict = spec.validate(as_case(case), 4, spec.inputs(as_case(case), 4), actual)
            row["checks"]["vs_kernel"] = verdict["status"] == "pass"
            row["max_abs_error"]["vs_kernel"] = max(verdict["max_abs_error"].values())
        rows.append(finish(row))
    for m in (4, 8):
        for case in spec.cases(m):
            data = spec.inputs(case, m)
            mine = ref.compute(data["x"], data["scales"], data["bias"], m)
            theirs = torch_split(data["x"], data["scales"], data["bias"], m)
            row = {"set": "new", "id": case["id"], "m": m, "checks": {}, "max_abs_error": {}}
            for name in mine:
                result = compare(mine[name], theirs[name].numpy(), SPLIT_FP32)
                row["checks"][f"vs_torch:{name}"] = result["ok"]
                row["max_abs_error"][f"vs_torch:{name}"] = result["max_abs_error"]
            rows.append(finish(row))
    report[op] = rows

    # ---------------- pre_big_fuse ----------------
    op = "pre_big_fuse"
    spec = load_opspec(op)
    ref = spec.reference
    legacy = load("legacy_big", "scripts/pre_big_fuse/check-results.py")

    def host_config(case):
        return {"splits": case["splits"], "tokens": case["tokens"], "hidden": case["hidden"],
                "eps": 1e-6, "profile": case["profile"], "post_mult": 2, "sinkhorn_repeat": 10}

    rows = []
    for case in json.loads((REPO / "scripts/pre_big_fuse/cases.json").read_text()):
        mine = ref.reference(case, 4)
        theirs = legacy.reference(host_config(case))
        row = {"set": "historical", "id": case["id"], "m": 4, "checks": {}, "max_abs_error": {}}
        for name in ("post_mix", "comb_mix"):
            result = compare(mine[name], theirs[name], BIG_FP32)
            row["checks"][f"vs_host:{name}"] = result["ok"]
            row["max_abs_error"][f"vs_host:{name}"] = result["max_abs_error"]
        row["checks"]["vs_host:layer_bits"] = same_bits(mine["layer_input"], theirs["layer_input"])["ok"]
        actual = kernel_outputs(op, case["id"], spec, case, 4)
        if actual is not None:
            verdict = spec.validate(case, 4, spec.inputs(case, 4), actual)
            row["checks"]["vs_kernel"] = verdict["status"] == "pass"
            row["max_abs_error"]["vs_kernel"] = max(verdict["max_abs_error"].values())
        rows.append(finish(row))
    for m in (4, 8):
        for case in spec.cases(m):
            data = spec.inputs(case, m)
            mine = ref.compute(data["mul"], data["sq"], data["scale"], data["bias"], data["residual"])
            theirs = torch_big(data["mul"], data["sq"], data["scale"], data["bias"], data["residual"], m)
            row = {"set": "new", "id": case["id"], "m": m, "quadrant": case["quadrant"], "checks": {}, "max_abs_error": {}}
            for name in ("post_mix", "comb_mix"):
                result = compare(mine[name], theirs[name], BIG_FP32)
                row["checks"][f"vs_torch:{name}"] = result["ok"]
                row["max_abs_error"][f"vs_torch:{name}"] = result["max_abs_error"]
            row["checks"]["vs_torch:layer_bits"] = same_bits(mine["layer_input"], theirs["layer_input"])["ok"]
            if m == 4 and not case["quadrant"]:
                host = legacy.reference(host_config(case))
                for name in ("post_mix", "comb_mix"):
                    result = compare(mine[name], host[name], BIG_FP32)
                    row["checks"][f"vs_host:{name}"] = result["ok"]
                    row["max_abs_error"][f"vs_host:{name}"] = result["max_abs_error"]
                row["checks"]["vs_host:layer_bits"] = same_bits(mine["layer_input"], host["layer_input"])["ok"]
            rows.append(finish(row))
    report[op] = rows

    write_json(RESULTS / "reference_crosscheck.json", report)
    failed = 0
    for op, rows in report.items():
        bad = [row for row in rows if not row["ok"]]
        failed += len(bad)
        worst = max((value for row in rows for value in row["max_abs_error"].values()), default=0.0)
        print(f"{op}: {len(rows)} rows ({sum(r['ok'] for r in rows)} ok), worst max_abs_error={worst:.3g}")
        for row in bad:
            print("  FAILED", {k: v for k, v in row.items() if k in ("set", "id", "m", "max_abs_error")},
                  {k: v for k, v in row["checks"].items() if not v})
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
