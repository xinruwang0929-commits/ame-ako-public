"""本轮实验共用的路径、工具链位置、哈希、子进程调用和记录写盘。

只读复用仓库里已有的工具链、gem5 和 MutaKernel 校验源码；所有输出都落在实验目录内。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
BUDDY = REPO / "build/ame-dialect/buddy/bin"
LLVM = REPO / "build/ame-dialect/llvm/bin"
ENGINE = Path.home() / "AME_gem5"
TOOL = ENGINE / "toolchain/install"
GEM5 = ENGINE / "build/RISCV/gem5.opt"
EXAMPLE = REPO / "external/ame-dialect/buddy-mlir/examples/AMEDialect/gem5"
GUEST_WRITE_S = REPO / "kernels/pre_split_mixes/guest_write.S"
MUTA = REPO / "references/mutakernel-validation"
FEATURES = "+m,+a,+f,+d,+c,+xame,+xame-gem5"
GEM5_COMMIT = "6677b2c8f6e76363050427009d47c5481f9e53bf"
TIMING = "gem5 Atomic SE: C wrapper entry to first instruction back in main"

RUNS = EXP / "runs"
RESULTS = EXP / "results"
OPERATORS = EXP / "operators"
OPERATOR_NAMES = ("pre_split_mixes", "pre_big_fuse")


class StageError(Exception):
    """某个流水线阶段以非零退出码结束。"""

    def __init__(self, stage, exit_code, log):
        super().__init__(f"{stage} failed with exit code {exit_code} (log: {log})")
        self.stage = stage
        self.exit_code = exit_code
        self.log = str(log)


class Steps:
    """按顺序执行子进程，把每条命令、退出码和用时记入 JSON，输出写进日志文件。"""

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.records = []

    def run(self, stage, cmd, check=True, log=None):
        cmd = [str(part) for part in cmd]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = Path(log) if log is not None else self.log_dir / f"{len(self.records):02d}_{stage}.log"
        started = time.time()
        with log.open("wb") as sink:
            proc = subprocess.run(cmd, stdout=sink, stderr=subprocess.STDOUT)
        self.records.append({
            "stage": stage, "command": cmd, "exit_code": proc.returncode,
            "seconds": round(time.time() - started, 3), "log": str(log),
        })
        if check and proc.returncode != 0:
            raise StageError(stage, proc.returncode, log)
        return proc.returncode

    def note(self, stage, error):
        """记录一个在 Python 里判定失败、没有退出码的阶段。"""
        self.records.append({"stage": stage, "command": [], "exit_code": None, "seconds": 0, "error": str(error)[-2000:]})

    def failed_stage(self):
        for record in self.records:
            if record["exit_code"] not in (0, None) or "error" in record:
                return record["stage"]
        return None


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def load_validation():
    """导入仓库自带的 MutaKernel 校验源码（与旧 validate-*.py 相同的入口）。"""
    if str(MUTA) not in sys.path:
        sys.path.insert(0, str(MUTA))
    from src.validation import (
        ExecutionConfig, OracleConfig, Tolerance, ValidationStatus, compare_outputs, validate_pair,
    )
    return types.SimpleNamespace(
        ExecutionConfig=ExecutionConfig, OracleConfig=OracleConfig, Tolerance=Tolerance,
        ValidationStatus=ValidationStatus, compare_outputs=compare_outputs, validate_pair=validate_pair,
    )


def gem5_revision():
    return subprocess.run(["git", "-C", str(ENGINE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def toolchain_info():
    def first(cmd):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else ""

    return {
        "buddy-opt": first([str(BUDDY / "buddy-opt"), "--version"]),
        "clang": first([str(LLVM / "clang"), "--version"]),
        "gem5_commit": gem5_revision(),
        "features": FEATURES,
    }
