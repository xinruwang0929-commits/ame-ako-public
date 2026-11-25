#!/usr/bin/env python3
"""用相同输入对照基线和候选版，逐位比输出并统计算子区间。"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess



WORK = Path(__file__).resolve().parents[1]
MNEMONICS = ("mls.1r", "mss.1r", "msettyp")
DIS_LINE = re.compile(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+([\w.]+)")
TRACE_LINE = re.compile(r"^\s*(\d+):\s+system\.cpu:\s+T0\s*:\s+0x([0-9a-f]+)\s+@(\S+)")
# 为新算子增加其输出名，并提供 scripts/<算子>/run-ame-dialect.sh 即可。
OUTPUTS = {
    "pre_split_mixes": ("pre", "post", "comb"),
    "pre_big_fuse": ("post_mix", "comb_mix", "layer_input"),
}


def select_counts(ops):
    return {op: ops[op] for op in MNEMONICS}


def measure(run, kernel):
    # 反汇编提供真实助记符。动态计数以执行跟踪的 PC 匹配这些指令。
    with (run / "kernel.dis").open() as stream:
        addresses = {int(match[1], 16): match[2] for line in stream if (match := DIS_LINE.match(line))}
    if not addresses:
        raise ValueError(f"{run}: empty kernel disassembly")

    entry = f"_mlir_ciface_{kernel}"
    starts = []
    end = None
    last_symbol = None
    dynamic = Counter()
    instructions = 0
    with (run / "m5out/exec.log").open() as stream:
        for line in stream:
            if not (match := TRACE_LINE.match(line)):
                continue
            tick, address, symbol = int(match[1]), int(match[2], 16), match[3]
            if symbol == entry:
                starts.append(tick)
            if not starts or end is not None:
                continue
            # 入口到返回 main 的第一条指令。包含包装、算子及其内部调用。
            if symbol.startswith("main+"):
                if last_symbol.split("+")[0] != entry:
                    raise ValueError(f"{run}: expected a return from {entry}, got {last_symbol}")
                end = tick
                continue
            last_symbol = symbol
            instructions += 1
            if address in addresses:
                dynamic[addresses[address]] += 1
    if len(starts) != 1 or end is None:
        raise ValueError(f"{run}: expected one call interval for {entry}")
    stats = (run / "m5out/stats.txt").read_text()
    sim_freq = int(re.search(r"(?m)^simFreq\s+(\d+)", stats)[1])
    ticks = end - starts[0]
    return {
        "run": str(run), "entry_tick": starts[0], "return_tick": end,
        "kernel_ticks": ticks, "kernel_us": ticks * 1e6 / sim_freq,
        "roi_trace_instructions": instructions,
        "static_instructions": select_counts(Counter(addresses.values())),
        "dynamic_instructions": select_counts(dynamic),
    }


def invoke(kernel, variant, candidate=None):
    # 只复跑所选算子。两个版本继承同样的测试维度和其余环境。
    script = WORK / "scripts" / kernel / "run-ame-dialect.sh"
    env = {**os.environ, "AME_KERNEL_TRACE": "1", "AME_KERNEL_VARIANT": variant,
           "AME_RUN_SLOT": f"comparison/{variant}"}
    env.pop("AME_CANDIDATE_MLIR", None)
    if candidate is not None:
        env["AME_CANDIDATE_MLIR"] = str(candidate)
    result = subprocess.run(["bash", script], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(result.stdout)
    run = Path(re.search(r"(?m)^Run directory: (.+)$", result.stdout)[1])
    return run, measure(run, kernel)


def require_equal(baseline, optimized, files):
    for name in files:
        if (baseline / name).read_bytes() != (optimized / name).read_bytes():
            raise ValueError(f"{baseline.name} and {optimized.name}: {name} differs")


def compare(kernel, report_path, candidate=None):
    baseline_run, baseline = invoke(kernel, "baseline")
    variant = "candidate" if candidate is not None else "reuse-tiles"
    optimized_run, optimized = invoke(kernel, variant, candidate)
    files = [f"{name}.{suffix}" for name in OUTPUTS[kernel] for suffix in ("hex", "csv")]
    same_inputs = ["gem5_driver.c", "driver.o", "gem5-commit.txt", "run-se.py"]
    config = baseline_run / "config.json"
    inputs = {"tokens": 3}
    if config.exists():
        same_inputs.append(config.name)
        inputs = json.loads(config.read_text())
    require_equal(baseline_run, optimized_run, [*same_inputs, *files])
    pct = (baseline["kernel_ticks"] - optimized["kernel_ticks"]) / baseline["kernel_ticks"] * 100
    report = {
        "kernel": kernel, "inputs": inputs,
        "timing": "gem5 Atomic SE: C wrapper entry to first instruction back in main",
        "identical_output_files": files, "baseline": baseline, variant.replace("-", "_"): optimized,
        "roi_time_reduction_percent": pct,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{kernel}: {baseline['kernel_us']:.3f} → {optimized['kernel_us']:.3f} µs ({pct:+.2f}% 降幅)")
    print(f"Comparison: {report_path}")
    print("CORRECT=True")
    print(f"METRIC kernel_ticks={optimized['kernel_ticks']}")


def main():
    parser = argparse.ArgumentParser(description="一次只对照一个算子，测试维度沿用该算子的环境变量。")
    parser.add_argument("kernel", choices=OUTPUTS, help="要运行的算子")
    parser.add_argument("--candidate", type=Path, help="要对照的候选 AME MLIR 文件")
    args = parser.parse_args()
    kernel = args.kernel
    candidate = args.candidate
    if candidate is not None:
        if kernel != "pre_split_mixes":
            parser.error("--candidate 目前支持 pre_split_mixes")
        candidate = candidate.resolve()
        if candidate.suffix != ".mlir" or not candidate.is_file():
            parser.error(f"候选必须是存在的 .mlir 文件：{candidate}")
        if candidate.is_relative_to(WORK / "outputs"):
            parser.error("候选请放在 outputs/ 之外：评测会刷新结果目录")
    directory = WORK / "outputs" / kernel / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / ("candidate-comparison.json" if candidate is not None else "comparison.json")
    # 比较期间锁住同一算子的对照入口，避免两组 baseline/reuse-tiles 相互混用。
    with (directory / ".comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report.unlink(missing_ok=True)
        compare(kernel, report, candidate)


if __name__ == "__main__":
    main()
