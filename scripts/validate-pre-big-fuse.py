#!/usr/bin/env python3
"""Compile and validate pre_big_fuse across its fixed gem5 Atomic SE suite."""
import argparse
from dataclasses import asdict
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "pre_big_fuse"
DEFAULT = ROOT / "kernels/pre_big_fuse/pre_big_fuse.mlir"
MUTA = ROOT / "references/mutakernel-validation"
GEM5_COMMIT = "6677b2c8f6e76363050427009d47c5481f9e53bf"
MUTA_COMMIT = "693e407893c0ffb66dc1fb4661dea6e02506be77"

if not (MUTA / "src/validation/__init__.py").is_file():
    raise SystemExit(f"Missing MutaKernel validation sources at {MUTA}")
sys.path.insert(0, str(MUTA))
from src.validation import OracleConfig, Tolerance, ValidationStatus, compare_outputs


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load_module("ame_compare", "scripts/compare-ame-tiles.py")
host = load_module("big_fuse_reference", "scripts/pre_big_fuse/check-results.py")
ORACLE = OracleConfig(dtype_tolerances={torch.float32: Tolerance(rtol=2e-6, atol=2e-7)},
                      equal_nan=False)


def tensors(run, config):
    expected, actual = {}, {}
    for name, rows in host.reference(config).items():
        words = [line.split(",") for line in (run / f"{name}.hex").read_text().splitlines()]
        if name == "layer_input":
            # Compare raw BF16 words exactly, including the sign of zero.
            expected[name] = torch.tensor(rows, dtype=torch.int32)
            actual[name] = torch.tensor([[int(word, 16) for word in row] for row in words],
                                        dtype=torch.int32)
        else:
            expected[name] = torch.tensor(rows, dtype=torch.float32)
            actual[name] = torch.tensor(
                [[struct.unpack(">f", bytes.fromhex(word))[0] for word in row] for row in words],
                dtype=torch.float32,
            )
    return expected, actual


def run_case(case, candidate):
    os.environ.update(BIG_FUSE_SPLITS=str(case["splits"]), BIG_FUSE_TOKENS=str(case["tokens"]),
                      BIG_FUSE_HIDDEN=str(case["hidden"]), BIG_FUSE_PROFILE=str(case["profile"]),
                      BIG_FUSE_EXTERNAL_ORACLE="1")
    run, timing = compare.invoke(KERNEL, "candidate", candidate)
    config = json.loads((run / "config.json").read_text())
    if any(config[key] != case[key] for key in ("splits", "tokens", "hidden", "profile")):
        raise ValueError("Actual test configuration differs from the fixed case")
    sim = json.loads((run / "m5out/result.json").read_text())
    if (sim["cpu"], sim["mode"]) != ("atomic", "syscall-emulation"):
        raise ValueError("Expected gem5 Atomic SE")
    expected, actual = tensors(run, config)
    result = compare_outputs(expected, actual, ORACLE)
    return {**case, "status": result.status.value, "kernel_ticks": timing["kernel_ticks"],
            "oracle": asdict(result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT)
    candidate = parser.parse_args().candidate.resolve()
    if not candidate.is_file() or candidate.suffix != ".mlir" or candidate.is_relative_to(ROOT / "outputs"):
        parser.error("Specify an existing .mlir file outside outputs/")
    revision = subprocess.check_output(
        ["git", "-C", str(Path.home() / "AME_gem5"), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != GEM5_COMMIT:
        raise SystemExit(f"Unexpected gem5 revision: {revision}")
    cases = json.loads((ROOT / "scripts/pre_big_fuse/cases.json").read_text())
    directory = ROOT / "outputs" / KERNEL / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    with (directory / ".comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for case in cases:
            try:
                record = run_case(case, candidate)
            except (ValueError, OSError, SystemExit) as error:
                record = {**case, "status": "inconclusive", "error": str(error)[-2500:]}
            records.append(record)
            print(f"{case['id']}: {record['status']}, {record.get('kernel_ticks', 'N/A')} ticks", flush=True)
        passed = bool(records) and all(record["status"] == ValidationStatus.PASS.value for record in records)
        total = sum(record["kernel_ticks"] for record in records) if passed else None
        report = {"passed": passed, "candidate": str(candidate), "kernel_ticks_total": total,
                  "gem5_commit": revision, "mutakernel_commit": MUTA_COMMIT,
                  "timing": "gem5 Atomic SE: C wrapper entry to first instruction back in main",
                  "fp32_rtol": 2e-6, "fp32_atol": 2e-7, "bf16_check": "raw bits",
                  "cases": records}
        (directory / "suite.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"CORRECT={passed}")
    if passed:
        print(f"METRIC kernel_ticks={total}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
