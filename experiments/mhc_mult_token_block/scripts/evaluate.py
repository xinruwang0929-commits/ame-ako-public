"""评测一个候选（算子 × M × B）的全部用例：编译 → 链接 → gem5 → 计时 → 解码 → MutaKernel 校验。

每个用例一个独立目录 runs/<算子>/m<M>/<标签>/<用例>/，保存实际命令、候选哈希、各阶段退出码、
逐组校验记录和 ticks。失败时记录失败阶段、用例和实际完成数。
离线编译检查只作诊断：只要 kernel.o 生成，就对全部用例做完整评测。

用法：
  python -B evaluate.py --operator pre_split_mixes --m 4 --block 1 --label b1 \
      --mlir operators/pre_split_mixes/m4/baseline/pre_split_mixes.m4.b1.mlir
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import importlib.util
from pathlib import Path
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OPERATORS, RESULTS, RUNS, TIMING, StageError, Steps, sha256_bytes, sha256_file, \
    toolchain_info, write_json
import pipeline

sys.dont_write_bytecode = True


def load_opspec(op):
    path = OPERATORS / op / "opspec.py"
    spec = importlib.util.spec_from_file_location(f"exp_opspec_{op}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode_values(words, digits):
    import numpy as np

    if digits == 8:
        return np.array([[struct.unpack(">f", bytes.fromhex(word))[0] for word in row] for row in words],
                        dtype=np.float32)
    return np.array([[int(word, 16) for word in row] for row in words], dtype=np.uint32)


def run_case(task):
    """一个用例的完整流水线。在子进程里执行。"""
    op, m, label, kernel_dir, case, keep_trace = task
    spec = load_opspec(op)
    run = RUNS / op / f"m{m}" / label / case["id"]
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    steps = Steps(run / "logs")
    record = {"case": case, "run_dir": str(run)}
    try:
        data = spec.inputs(case, m)
        include = None
        header = spec.driver_header(case, m)
        if header is not None:
            (run / "input-values.h").write_text(header)
            include = run / "input-values.h"
        driver_o = pipeline.compile_driver(spec.driver(), run, spec.driver_defines(case, m), include, steps)
        elf = run / f"{op}.elf"
        pipeline.link([driver_o, Path(kernel_dir) / "kernel.o"], elf, steps)
        kernel_dis = pipeline.disassemble(elf, op, run, steps)
        record["anchors"] = pipeline.anchors(kernel_dir, kernel_dis)
        record["gem5_exit_code"] = pipeline.simulate(run, elf, steps)
        record.update(pipeline.measure(run, op))
        words = pipeline.decode(run, spec.output_spec(case, m))
        record["output_sha256"] = {
            name: sha256_bytes(("\n".join(",".join(row) for row in rows) + "\n").encode())
            for name, rows in words.items()}
        digits = {entry[0]: entry[3] for entry in spec.output_spec(case, m)}
        actual = {name: decode_values(rows, digits[name]) for name, rows in words.items()}
        record.update(spec.validate(case, m, data, actual))
        if record["status"] != "pass":
            record["failed_stage"] = "mutakernel"
    except (StageError, ValueError, OSError, KeyError, IndexError, struct.error) as error:
        steps.note("failed", error)
        record["status"] = "error"
        record["error"] = str(error)[-2000:]
    finally:
        if not keep_trace:
            pipeline.drop_trace(run)
        record["stages"] = steps.records
        record.setdefault("failed_stage", steps.failed_stage())
    return record


def evaluate(op, m, block, mlir, label, jobs=4, keep_trace=False, only=None, out=None, allow_unfrozen=False,
             probe_cases=None):
    spec = load_opspec(op)
    cases = spec.cases(m)
    if only:
        cases = [case for case in cases if case["id"] in only]
    if probe_cases is not None:
        # 诊断用的探针用例（例如尾块开销），不属于冻结用例，结果不计分。
        cases = probe_cases
    mlir = Path(mlir).resolve()
    digest = sha256_file(mlir)
    freeze = spec.freeze()
    scored = freeze["frozen"] and only is None and probe_cases is None

    kernel_dir = RUNS / op / f"m{m}" / "_kernels" / digest[:16]
    kernel_steps = Steps(kernel_dir / "logs")
    if kernel_dir.exists():
        shutil.rmtree(kernel_dir)
    try:
        pipeline.compile_kernel(mlir, kernel_dir, kernel_steps)
    except StageError as error:
        kernel_steps.note("failed", error)

    tasks = [(op, m, label, str(kernel_dir), case, keep_trace) for case in cases]
    if (kernel_dir / "kernel.o").is_file():
        with ProcessPoolExecutor(jobs) as pool:
            records = list(pool.map(run_case, tasks))
    else:
        stage = kernel_steps.failed_stage()
        records = [{"case": case, "status": "error", "failed_stage": stage,
                    "error": f"kernel compilation failed at stage {stage}"} for case in cases]

    statuses = [record["status"] for record in records]
    passed = bool(records) and all(status == "pass" for status in statuses)
    completed = sum(1 for record in records if "kernel_ticks" in record)
    report = {
        "operator": op, "mhc_mult": m, "block": block, "label": label,
        "mlir": str(mlir), "mlir_sha256": digest,
        "cases_file": str(OPERATORS / op / "cases" / "cases.json"),
        "cases_sha256": freeze["cases_sha256"], "cases_frozen": freeze["frozen"], "scored": scored,
        "case_ids": [case["id"] for case in cases],
        "passed": passed, "kernel_ticks_total": sum(r["kernel_ticks"] for r in records) if passed else None,
        "completed": completed, "case_count": len(records),
        "timing": TIMING, "toolchain": toolchain_info(),
        "driver": str(spec.driver()), "driver_sha256": sha256_file(spec.driver()),
        "kernel_stages": kernel_steps.records,
        "failures": [{"case": r["case"]["id"], "stage": r.get("failed_stage"), "status": r["status"],
                      "reason": r.get("reason"), "error": r.get("error")}
                     for r in records if r["status"] != "pass"],
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "cases": records,
    }
    target = Path(out) if out else RESULTS / op / f"m{m}" / f"{label}.json"
    write_json(target, report)
    print(f"{op} m={m} B={block} label={label} mlir={digest[:16]} passed={passed} "
          f"total={report['kernel_ticks_total']} completed={completed}/{len(records)} scored={scored}")
    for record in records:
        ticks = record.get("kernel_ticks")
        print(f"  {record['case']['id']:26s} {record['status']:12s} "
              f"ticks={ticks if ticks is not None else '-':>12} instrs={record.get('roi_instructions', '-'):>8} "
              f"mis={record.get('misaligned_fetches', '-'):>7}"
              + (f"  [{record.get('failed_stage')}] {str(record.get('error') or record.get('reason'))[:160]}" if record["status"] != "pass" else ""))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--operator", choices=("pre_split_mixes", "pre_big_fuse"), required=True)
    parser.add_argument("--m", type=int, choices=(4, 8), required=True)
    parser.add_argument("--block", type=int, required=True, help="token 分块大小，只用于记录")
    parser.add_argument("--mlir", type=Path, required=True)
    parser.add_argument("--label", required=True, help="b1、b2、b4、b8，或负对照的名字")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--keep-trace", action="store_true", help="保留 exec.log 供归因")
    parser.add_argument("--cases", help="只跑这些用例（逗号分隔）。这样的结果不计分")
    parser.add_argument("--allow-unfrozen", action="store_true", help="用例未冻结时也运行，结果标记为不计分")
    parser.add_argument("--out", type=Path, help="结果 JSON 的路径，默认 results/<算子>/m<M>/<标签>.json")
    parser.add_argument("--case-json", help="诊断探针：一段 JSON 数组，每个元素是一个用例。结果不计分")
    args = parser.parse_args()
    spec = load_opspec(args.operator)
    freeze = spec.freeze()
    probe_cases = json.loads(args.case_json) if args.case_json else None
    if not freeze["frozen"] and not (args.allow_unfrozen or args.cases or probe_cases is not None):
        raise SystemExit("cases are not frozen; run gen_cases.py --freeze first (or pass --allow-unfrozen)")
    only = None if probe_cases is not None else (args.cases.split(",") if args.cases else None)
    report = evaluate(args.operator, args.m, args.block, args.mlir, args.label, args.jobs, args.keep_trace,
                      only, args.out, args.allow_unfrozen, probe_cases)
    return 0 if report["passed"] and report["scored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
