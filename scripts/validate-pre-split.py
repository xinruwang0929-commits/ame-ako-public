#!/usr/bin/env python3
"""Run the fixed AME gem5 suite and validate outputs against a CPU oracle."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ame_compare", ROOT / "scripts/compare-ame-tiles.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
MUTA_REV = "693e407893c0ffb66dc1fb4661dea6e02506be77"
VALIDATION_MODULES = ("__init__", "executor", "inputs", "oracle", "state", "types")
for name in ("mutakernel-validation", "mutakernel-693e407", "MutaKernel_v2"):
    muta = ROOT / "references" / name
    if name == "MutaKernel_v2":
        import subprocess
        rev = subprocess.run(["git", "-C", str(muta), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
        if rev.returncode or rev.stdout.strip() != MUTA_REV:
            continue
    if all((muta / "src/validation" / f"{part}.py").is_file() for part in VALIDATION_MODULES):
        sys.path.insert(0, str(muta))
        break
else:
    raise SystemExit(f"MutaKernel validation source incomplete; expected revision {MUTA_REV}")
from src.validation import ExecutionConfig, ValidationStatus, validate_pair

KERNEL = "pre_split_mixes"
OUTPUTS = {"pre": 4, "post": 4, "comb": 16}


def inputs(case):
    tokens, profile = case["tokens"], case["profile"]
    row = torch.arange(tokens)[:, None]
    col = torch.arange(24)
    if profile == 1:
        x = ((row * 7 + col * 11) % 31 - 15).float() / 16
    elif profile == 2:
        x = ((row * 17 + col * 5) % 23 - 11).float() * 4
    else:
        x = ((row * 13 + col * 3) % 29 - 14).float() / 8
    bias = torch.tensor(case["mhc_base"], dtype=torch.float32)
    scales = case["mhc_scale"]
    scale = torch.tensor([scales[0]] * 4 + [scales[1]] * 4 + [scales[2]] * 16,
                         dtype=torch.float32)
    return x, scale, bias


def reference(x, scale, bias):
    z = x * scale + bias
    sigmoid = 1 / (1 + torch.exp(-z[:, :8]))
    return {"pre": sigmoid[:, :4] + 1e-6, "post": sigmoid[:, 4:8] * 2, "comb": z[:, 8:]}


def outputs(run, tokens):
    result = {}
    for name, width in OUTPUTS.items():
        rows = (run / f"{name}.hex").read_text().splitlines()
        words = [row.split(",") for row in rows]
        if len(words) != tokens or any(len(row) != width for row in words):
            raise ValueError(f"Unexpected shape for {name}")
        result[name] = torch.tensor(
            [[struct.unpack(">f", bytes.fromhex(word))[0] for word in row] for row in words],
            dtype=torch.float32,
        )
    return result


def validate(expected_args, observed):
    return validate_pair(
        reference,
        lambda *_: observed,
        args=expected_args,
        execution_config=ExecutionConfig(include_cuda_rng=False, synchronize_cuda_timing=False),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    candidate = parser.parse_args().candidate.resolve()
    if candidate.suffix != ".mlir" or not candidate.is_file() or candidate.is_relative_to(ROOT / "outputs"):
        parser.error("Specify an existing .mlir file outside outputs/")
    cases = json.loads((ROOT / "scripts/pre_split_mixes/cases.json").read_text())
    directory = ROOT / "outputs" / KERNEL / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / "suite.json"
    records = []
    with (directory / ".comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report.unlink(missing_ok=True)
        for case in cases:
            tokens, profile = case["tokens"], case["profile"]
            os.environ.update(AME_TOKENS=str(tokens), AME_INPUT_PROFILE=str(profile))
            args = inputs(case)
            baseline_dir, baseline = compare.invoke(KERNEL, "baseline")
            candidate_dir, measured = compare.invoke(KERNEL, "candidate", candidate)
            compare.require_equal(baseline_dir, candidate_dir, [
                "config.json", "driver.o", "run-se.py", "gem5-commit.txt",
            ])
            base = validate(args, outputs(baseline_dir, tokens))
            result = validate(args, outputs(candidate_dir, tokens))
            records.append({
                **case,
                "baseline_ticks": baseline["kernel_ticks"],
                "candidate_ticks": measured["kernel_ticks"],
                "baseline_oracle": base.to_dict(),
                "candidate_oracle": result.to_dict(),
            })
            print(f"{case['id']}: {base.status.value}/{result.status.value}, "
                  f"{baseline['kernel_ticks']} -> {measured['kernel_ticks']} ticks")
        passed = all(r["baseline_oracle"]["status"] == ValidationStatus.PASS.value
                     and r["candidate_oracle"]["status"] == ValidationStatus.PASS.value for r in records)
        report.write_text(json.dumps({"passed": passed, "cases": records}, indent=2) + "\n")
    print(f"CORRECT={passed}")
    if passed:
        print(f"METRIC kernel_ticks={sum(r['candidate_ticks'] for r in records)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
