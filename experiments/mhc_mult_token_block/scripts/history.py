"""用新流水线复跑两个 M=4 历史原始版，逐组核对历史 ticks。

输入、驱动、MLIR、编译和仿真命令都与旧入口相同，只是产物写进本轮 runs/<算子>/history/。
历史记录：trajectory/pre_split_mixes/20261124_162803_baseline/suite.json（十组）
          trajectory/pre_big_fuse/20261126_161831_baseline/suite.json（八组）
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO, RESULTS, RUNS, TIMING, StageError, Steps, read_json, sha256_file,
                    toolchain_info, write_json)
import pipeline

HISTORY = {
    "pre_split_mixes": {
        "suite": REPO / "trajectory/pre_split_mixes/20261124_162803_baseline/suite.json",
        "cases": REPO / "scripts/pre_split_mixes/cases.json",
        "total": 222_512_000,
    },
    "pre_big_fuse": {
        "suite": REPO / "trajectory/pre_big_fuse/20261126_161831_baseline/suite.json",
        "cases": REPO / "scripts/pre_big_fuse/cases.json",
        "total": 698_211_000,
    },
}
SOURCE = {
    "pre_split_mixes": (REPO / "kernels/pre_split_mixes/pre_split_mixes.mlir",
                        REPO / "kernels/pre_split_mixes/gem5_driver.c", "pre_split.elf"),
    "pre_big_fuse": (REPO / "kernels/pre_big_fuse/pre_big_fuse.mlir",
                     REPO / "kernels/pre_big_fuse/gem5_driver.c", "pre_big_fuse.elf"),
}


def historical_ticks(op):
    records = read_json(HISTORY[op]["suite"])["cases"]
    key = "kernel_ticks" if op == "pre_big_fuse" else "candidate_ticks"
    return {record["id"]: record[key] for record in records}


def input_header(case):
    """与旧 run-ame-dialect.sh 相同的 input-values.h。"""
    lines = []
    for field, macro in (("mhc_scale", "AME_SCALE_VALUES"), ("mhc_base", "AME_BASE_VALUES")):
        literals = ", ".join(float(v).hex() + "f" for v in case[field])
        lines.append(f"#define {macro} {{{literals}}}")
    return "\n".join(lines) + "\n"


def output_spec(op, case):
    if op == "pre_split_mixes":
        tokens = case["tokens"]
        return [("pre", tokens, 4, 8), ("post", tokens, 4, 8), ("comb", tokens, 16, 8)]
    tokens, hidden = case["tokens"], case["hidden"]
    return [("post_mix", tokens, 4, 8), ("comb_mix", tokens, 16, 8), ("layer_input", tokens, hidden, 4)]


def run_case(op, case):
    """跑一个历史用例，返回 ticks、指令构成和各阶段退出码。"""
    run = RUNS / op / "history" / case["id"]
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    steps = Steps(run / "logs")
    mlir, driver, elf_name = SOURCE[op]
    record = {"operator": op, "case": case, "run_dir": str(run)}
    try:
        include, defines = None, []
        if op == "pre_split_mixes":
            (run / "input-values.h").write_text(input_header(case))
            include = run / "input-values.h"
            defines = [("AME_TOKENS", case["tokens"]), ("AME_INPUT_PROFILE", case["profile"])]
        else:
            defines = [("BIG_FUSE_SPLITS", case["splits"]), ("BIG_FUSE_TOKENS", case["tokens"]),
                       ("BIG_FUSE_HIDDEN", case["hidden"]), ("BIG_FUSE_PROFILE", case["profile"])]
        record["driver_sha256"] = sha256_file(driver)
        driver_o = pipeline.compile_driver(driver, run, defines, include, steps)
        pipeline.link([driver_o, RUNS / op / "history" / "_kernel" / "kernel.o"], run / elf_name, steps)
        kernel_dis = pipeline.disassemble(run / elf_name, op, run, steps)
        code = pipeline.simulate(run, run / elf_name, steps)
        record["gem5_exit_code"] = code
        record.update(pipeline.measure(run, op))
        outputs = pipeline.decode(run, output_spec(op, case))
        values = [struct.unpack(">f", bytes.fromhex(w.ljust(8, "0")))[0]
                  for words in outputs.values() for row in words for w in row]
        record["nonfinite_outputs"] = sum(not math.isfinite(v) for v in values)
        record["stages"] = steps.records
    except (StageError, ValueError, OSError, struct.error) as error:
        steps.note("failed", error)
        record["error"] = str(error)[-1500:]
        record["stages"] = steps.records
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=HISTORY, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--keep-trace", action="store_true")
    args = parser.parse_args()
    op = args.operator
    mlir, driver, _ = SOURCE[op]
    cases = read_json(HISTORY[op]["cases"])
    expected = historical_ticks(op)
    assert [case["id"] for case in cases] == list(expected), "case order differs from the historical record"

    kernel_dir = RUNS / op / "history" / "_kernel"
    if kernel_dir.exists():
        shutil.rmtree(kernel_dir)
    kernel_steps = Steps(kernel_dir / "logs")
    pipeline.compile_kernel(mlir, kernel_dir, kernel_steps)

    with ProcessPoolExecutor(args.jobs) as pool:
        records = list(pool.map(run_case, [op] * len(cases), cases))
    for record in records:
        record["historical_ticks"] = expected[record["case"]["id"]]
        record["ticks_match"] = record.get("kernel_ticks") == record["historical_ticks"]
        if not args.keep_trace:
            pipeline.drop_trace(Path(record["run_dir"]))

    measured = [r["kernel_ticks"] for r in records if "kernel_ticks" in r]
    all_match = all(r["ticks_match"] for r in records)
    report = {
        "operator": op, "mlir": str(mlir), "mlir_sha256": sha256_file(mlir),
        "driver": str(driver), "driver_sha256": sha256_file(driver),
        "cases": records, "all_match": all_match, "historical_total": HISTORY[op]["total"],
        "reproduced_total": sum(measured) if len(measured) == len(records) else None,
        "timing": TIMING, "toolchain": toolchain_info(),
        "kernel_stages": kernel_steps.records,
    }
    write_json(RESULTS / "history" / f"{op}.json", report)
    for record in records:
        got = record.get("kernel_ticks")
        state = f"reproduced {got:,} match={record['ticks_match']}" if got is not None else f"FAILED {record.get('error')}"
        print(f"{record['case']['id']}: historical {record['historical_ticks']:,} {state}")
    print(f"{op}: all_match={all_match} reproduced_total={report['reproduced_total']} "
          f"historical_total={HISTORY[op]['total']}")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
