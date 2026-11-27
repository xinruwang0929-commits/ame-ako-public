"""一个用例的完整流水线：编译 → 链接 → gem5 → 计时 → 解码。

每条命令都对应 scripts/<算子>/run-ame-dialect.sh 里的同一条命令，只是产物全部写进本轮 runs/。
计时代码与 scripts/compare-ame-tiles.py 的 measure() 逐行对应。
"""
from __future__ import annotations

from collections import Counter
import fcntl
import json
from pathlib import Path
import re

from common import BUDDY, EXAMPLE, FEATURES, GEM5, GUEST_WRITE_S, LLVM, RUNS, TOOL, StageError, Steps

SHARED = RUNS / "_shared"
TRACE_LINE = re.compile(
    r"^\s*(\d+):\s+system\.cpu:\s*T0\s*:\s*0x([0-9a-f]+)\s+@(\S+)\s*:\s+(.*?)\s*:\s+(\w+)\s*:\s*(.*)$")
TRACE_ADDRESS = re.compile(r"\bA=0x([0-9a-f]+)")
TRACE_VALUE = re.compile(r"(?<!\w)D=0x([0-9a-f]+)\s*$")
DIS_LINE = re.compile(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+([\w.]+)")
# 与旧脚本逐项检查的 intrinsic 相同；这里只作诊断记录，不作为评测门槛。
ANCHOR_OPS = ("ame.acquire", "msettyp", "mls.rm", "mmul.ew", "madd.ew", "mss.rm", "ame.release")

# gem5 跟踪里的助记符（点号写成下划线，AME 指令带 ztt_ 前缀）。
LOADS = {"lw", "ld", "flw", "fld", "lb", "lbu", "lh", "lhu", "lwu",
         "c_lw", "c_ld", "c_lwsp", "c_ldsp", "c_flwsp", "c_fldsp"}
STORES = {"sw", "sd", "fsw", "fsd", "sb", "sh", "c_sw", "c_sd", "c_swsp", "c_sdsp", "c_fswsp", "c_fsdsp"}
CONTROL = {"beq", "bne", "blt", "bge", "bltu", "bgeu", "jal", "jalr", "j", "c_j", "c_jr", "c_jal", "c_jalr",
           "c_beqz", "c_bnez", "c_bltz", "c_bgez", "auipc"}
# 结果可能是地址的整数指令。用来识别 sp 的变化和算子栈帧里 64 字节对齐的 tile 缓冲区地址。
INT_OPS = {"addi", "add", "andi", "ori", "xori", "sub", "slli", "srli", "srai", "lui", "auipc",
           "c_addi", "c_add", "c_andi", "c_and", "c_or", "c_mv", "c_li", "c_slli", "c_addi16sp", "c_addi4spni"}


def is_memory(mnemonic):
    return "load" if mnemonic in LOADS else "store" if mnemonic in STORES else None


def classify(mnemonic):
    """按跟踪行里的助记符归入指令类别；访存再按地址细分。"""
    if mnemonic.startswith("ztt_mls_1") or mnemonic.startswith("ztt_mss_1"):
        return "tile_reg_copy"
    if mnemonic.startswith("ztt_mls"):
        return "tile_load"
    if mnemonic.startswith("ztt_mss"):
        return "tile_store"
    if mnemonic in ("ztt_msettyp", "ztt_mgettyp"):
        return "tile_config"
    if mnemonic.startswith("ztt_ame"):
        return "ame_ownership"
    if mnemonic.startswith("ztt_"):
        return "tile_arith"
    if mnemonic in CONTROL:
        return "control"
    if mnemonic[0] == "f" or mnemonic.startswith("c_f"):
        return "scalar_fp"
    return "scalar_int"


def compile_kernel(mlir, out, steps):
    """手写 AME MLIR → 可重定位的 kernel.o。四个阶段与旧脚本相同。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    handwritten = out / "00_handwritten.mlir"
    handwritten.write_bytes(Path(mlir).read_bytes())
    lowered, llvm_mlir, ll, obj = (out / name for name in
                                   ("01_ame_lowered.mlir", "02_llvm.mlir", "kernel.ll", "kernel.o"))
    steps.run("lower-ame", [BUDDY / "buddy-opt", handwritten, "--lower-ame", "-o", lowered])
    steps.run("lower-llvm", [BUDDY / "buddy-opt", lowered,
                             "--convert-scf-to-cf", "--expand-strided-metadata", "--lower-affine",
                             "--convert-math-to-libm", "--convert-math-to-llvm", "--convert-arith-to-llvm",
                             "--convert-cf-to-llvm", "--convert-func-to-llvm", "--finalize-memref-to-llvm",
                             "--reconcile-unrealized-casts", "-o", llvm_mlir])
    steps.run("translate", [BUDDY / "buddy-translate", "--buddy-to-llvmir", llvm_mlir, "-o", ll])
    steps.run("llc", [BUDDY / "buddy-llc", ll, "-mtriple=riscv64-unknown-elf", f"-mattr={FEATURES}",
                      "-target-abi=lp64d", "-code-model=medium", "-verify-machineinstrs",
                      "-filetype=obj", "-o", obj])
    return obj


def compile_driver(source, out, defines=(), include=None, steps=None):
    """Clang 编译 guest 驱动。defines 是 (宏名, 值) 的序列。"""
    out = Path(out)
    cmd = [LLVM / "clang", "--target=riscv64-unknown-linux-gnu", "-march=rv64gc", "-mabi=lp64d"]
    if include is not None:
        cmd += ["-include", include]
    for name, value in defines:
        cmd.append(f"-D{name}={value}")
    cmd += ["-O2", "-ffreestanding", "-fno-builtin", "-ffp-contract=off", "-fno-pic", "-fno-pie",
            "-c", source, "-o", out / "driver.o"]
    steps.run("driver", cmd)
    return out / "driver.o"


def shared():
    """_start、输出系统调用封装和改过 ISA 扩展的 run-se.py 只构建一次。"""
    SHARED.mkdir(parents=True, exist_ok=True)
    with (SHARED / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        names = ("start.o", "guest_write.o", "run-se.py")
        if not all((SHARED / name).is_file() for name in names):
            steps = Steps(SHARED / "logs")
            asm = [LLVM / "llvm-mc", "-triple=riscv64", f"-mattr={FEATURES}", "-target-abi=lp64d", "-filetype=obj"]
            steps.run("asm-start", [*asm, EXAMPLE / "demo-start.S", "-o", SHARED / "start.o"])
            steps.run("asm-guest-write", [*asm, GUEST_WRITE_S, "-o", SHARED / "guest_write.o"])
            text = (EXAMPLE / "run-se.py").read_text()
            old, new = '"M", "Zicsr"', '"M", "F", "D", "Zcd", "Zicsr"'
            if text.count(old) != 1:
                raise StageError("sed-run-se", 1, EXAMPLE / "run-se.py")
            (SHARED / "run-se.py").write_text(text.replace(old, new))
        fcntl.flock(lock, fcntl.LOCK_UN)
    return SHARED


def link(objects, elf, steps):
    base = shared()
    steps.run("link", [TOOL / "bin/ld.lld", "-m", "elf64lriscv", "-static", "-e", "_start", "--no-relax",
                       base / "start.o", base / "guest_write.o", *objects, "-o", elf])
    return elf


def disassemble(elf, kernel, out, steps):
    """整份反汇编存盘，并单独摘出算子函数。"""
    out = Path(out)
    full = out / f"{Path(elf).stem}.dis"
    steps.run("objdump", [LLVM / "llvm-objdump", "-d", f"--mattr={FEATURES}", elf], log=full)
    head = re.compile(r"^[0-9a-f]+ <(.+)>:$")
    lines, inside = [], False
    for line in full.read_text().splitlines(keepends=True):
        match = head.match(line)
        if match:
            if inside:
                break
            inside = match[1] == kernel
        if inside:
            lines.append(line)
    kernel_dis = out / "kernel.dis"
    kernel_dis.write_text("".join(lines))
    return kernel_dis


def frame_size(kernel_dis):
    """算子函数 prologue 里的栈帧字节数。"""
    frame = re.search(r"addi\s+sp, sp, -(0x[0-9a-f]+|\d+)\b", Path(kernel_dis).read_text())
    return int(frame[1], 0) if frame else None


def anchors(kernel_dir, kernel_dis):
    """旧脚本逐项检查的 intrinsic 和助记符是否存在。只记录，不拦截。"""
    ir = (Path(kernel_dir) / "kernel.ll").read_text()
    dis = Path(kernel_dis).read_text()
    return {op: {"in_ir": f"llvm.riscv.ztt.{op}" in ir, "in_dis": op in dis} for op in ANCHOR_OPS}


def simulate(run_dir, elf, steps, trace=True):
    """gem5 syscall-emulation 模式运行 ELF；guest 的输出和 gem5 日志写进 run.log。"""
    run_dir = Path(run_dir)
    cmd = [GEM5, "-d", run_dir / "m5out"]
    if trace:
        cmd += ["--debug-flags=Exec", "--debug-file=exec.log"]
    cmd += [shared() / "run-se.py", "--binary", elf]
    return steps.run("gem5", cmd, check=False, log=run_dir / "run.log")


def sim_report(run_dir):
    path = Path(run_dir) / "m5out" / "result.json"
    return json.loads(path.read_text()) if path.is_file() else None


def function_map(run):
    """整份反汇编里的函数起始地址，用来把 .L 开头的局部标号归到所在的函数。"""
    starts = []
    for path in sorted(run.glob("*.dis")):
        if path.name == "kernel.dis":
            continue
        for line in path.open():
            match = re.match(r"^([0-9a-f]+) <(.+)>:$", line)
            if match:
                starts.append((int(match[1], 16), match[2]))
    return sorted(starts)


def owner_of(symbol, address, starts):
    name = symbol.split("+")[0]
    if not name.startswith("."):
        return name
    current = name
    for base, candidate in starts:
        if base <= address:
            current = candidate
        else:
            break
    return current


def measure(run_dir, kernel):
    """C wrapper 入口到返回 main 后第一条指令的 ticks，以及区间内的指令构成。

    跟踪里每条指令的 tick 是它执行完的时刻。区间等于“入口之后第一条指令”到“回到 main 的第一条指令”
    这一段里每条指令的取指时间之和：普通指令 1000，地址 ≡ 2 (mod 4) 的 4 字节指令 2000。
    roi_instructions 是这一段的指令数，misaligned_fetches 是其中的跨界取指数，所以
    kernel_ticks = 1000 × (roi_instructions + misaligned_fetches)。

    访存按地址分成三类：tile 缓冲区（算子栈帧内 64 字节对齐的 64 字节块，地址由某条整数指令算出）、
    栈上的其它位置（spill、保存的寄存器、包装函数的栈帧）、静态数据（驱动的输入和输出数组）。
    """
    run = Path(run_dir)
    addresses = {}
    for line in (run / "kernel.dis").open():
        match = DIS_LINE.match(line)
        if match:
            addresses[int(match[1], 16)] = match[2]
    if not addresses:
        raise ValueError(f"{run}: empty kernel disassembly")
    starts_map = function_map(run)

    entry = f"_mlir_ciface_{kernel}"
    starts, end, last_symbol = [], None, None
    dynamic, classes, functions = Counter(), Counter(), Counter()
    class_misaligned, function_misaligned, alignment = Counter(), Counter(), Counter()
    memory = Counter()          # (tile_buffer / stack_other / static, load / store)
    stack_blocks = Counter()    # (绝对地址的 64 字节块相对最深处 sp 的偏移, load / store)
    tile_bases = set()
    sp = sp_min = None          # 整个区间里最深的 sp
    frame_top = frame_bottom = None   # 算子函数自己的栈帧：入口处的 sp 和最深的 sp
    instructions = misaligned = 0
    unmodeled = []              # 取指时间模型解释不了的额外周期：(多出的 ticks, 指令文本)
    previous_tick = None
    with (run / "m5out/exec.log").open() as stream:
        for line in stream:
            match = TRACE_LINE.match(line)
            if not match:
                continue
            tick, address, symbol = int(match[1]), int(match[2], 16), match[3]
            if symbol == entry:
                starts.append(tick)
            if not starts or end is not None:
                continue
            if symbol.startswith("main+"):
                if last_symbol.split("+")[0] != entry:
                    raise ValueError(f"{run}: expected a return from {entry}, got {last_symbol}")
                end = tick
                four_byte = not match[4].startswith("c_")
                skewed = address % 4 == 2 and four_byte
                # 回到 main 的第一条指令自身的取指时间落在区间内。
                misaligned += skewed
                extra = tick - previous_tick - 1000 * (1 + skewed)
                if extra:
                    unmodeled.append((extra, match[4].strip()))
                continue
            last_symbol = symbol
            instructions += 1
            four_byte = not match[4].startswith("c_")
            skewed = address % 4 == 2 and four_byte
            if previous_tick is not None:
                extra = tick - previous_tick - 1000 * (1 + skewed)
                if extra:
                    unmodeled.append((extra, match[4].strip()))
            previous_tick = tick
            # 入口指令自身的取指时间在区间开始之前，不计入。
            misaligned += skewed and symbol != entry
            mnemonic, _, operands = match[4].partition(" ")
            kind = classify(mnemonic)
            classes[kind] += 1
            class_misaligned[kind] += skewed
            owner = owner_of(symbol, address, starts_map)
            functions[owner] += 1
            function_misaligned[owner] += skewed
            if address in addresses:
                dynamic[addresses[address]] += 1
                # 算子自己代码里 4 字节指令的两种对齐，用来估计整体平移 2 字节后的 ticks。
                if four_byte:
                    alignment["at2" if address % 4 == 2 else "at0"] += 1
            value = TRACE_VALUE.search(match[6])
            if value:
                number = int(value[1], 16)
                compact = operands.replace(" ", "")
                if mnemonic in INT_OPS and compact.startswith("sp,sp"):
                    sp = number
                    sp_min = number if sp_min is None else min(sp_min, number)
                    if owner == kernel:
                        frame_bottom = number if frame_bottom is None else min(frame_bottom, number)
                        if frame_top is None and mnemonic == "addi":
                            frame_top = number - int(compact.split(",")[2], 0)
                elif (owner == kernel and frame_top is not None and frame_bottom is not None
                      and mnemonic in INT_OPS and number % 64 == 0
                      and frame_bottom <= number and number + 64 <= frame_top):
                    tile_bases.add(number)
            access = is_memory(mnemonic)
            if access:
                where = TRACE_ADDRESS.search(match[6])
                if where is None:
                    continue
                at = int(where[1], 16)
                if sp_min is not None and at >= sp_min:
                    block = at - at % 64
                    memory[("tile_buffer" if block in tile_bases else "stack_other", access)] += 1
                    stack_blocks[block] += 1
                else:
                    memory[("static", access)] += 1
    if len(starts) != 1 or end is None:
        raise ValueError(f"{run}: expected one call interval for {entry}")

    stats = (run / "m5out/stats.txt").read_text()
    sim_freq = int(re.search(r"(?m)^simFreq\s+(\d+)", stats)[1])
    ticks = end - starts[0]
    tile_ops = {op: count for op, count in sorted(dynamic.items())
                if op.startswith(("mls.", "mss.", "mmul", "madd", "msub", "mrec", "mexp", "mreduce",
                                  "msettyp", "mgettyp", "ame."))}
    return {
        "entry_tick": starts[0], "return_tick": end,
        "kernel_ticks": ticks, "kernel_us": ticks * 1e6 / sim_freq,
        "roi_instructions": instructions, "misaligned_fetches": misaligned,
        # 模型解释不了的额外周期。看到的一种来源：内核第一条写入尚未映射的栈页的 store 会多花一次取指时间
        # （同一个指令第二次执行就正常了），每个二进制只发生一次，量级是 1000–2000 ticks。
        "tick_model_ok": not unmodeled,
        "unmodeled_ticks": sum(extra for extra, _ in unmodeled),
        "unmodeled_events": [{"extra_ticks": extra, "instruction": text} for extra, text in unmodeled[:8]],
        # 布局敏感性（诊断）：算子代码整体平移 2 字节后，原本对齐的 4 字节指令变成跨界取指，反之亦然。
        "kernel_ticks_shift2": ticks + 1000 * (alignment["at0"] - alignment["at2"]),
        "static_instructions": {op: sum(1 for m in addresses.values() if m == op) for op in ("mls.1r", "mss.1r", "msettyp")},
        "dynamic_instructions": {op: dynamic[op] for op in ("mls.1r", "mss.1r", "msettyp")},
        "kernel_static_instructions": len(addresses),
        "classes": dict(sorted(classes.items())),
        "class_misaligned": {k: v for k, v in sorted(class_misaligned.items()) if v},
        "functions": dict(functions.most_common()),
        "function_misaligned": {k: v for k, v in sorted(function_misaligned.items()) if v},
        "memory": {f"{place}_{access}": count for (place, access), count in sorted(memory.items())},
        "stack_blocks": {str(block): stack_blocks[block] for block in sorted(stack_blocks)},
        "tile_buffer_count": len(tile_bases),
        "kernel_frame_bytes": frame_size(run / "kernel.dis"),
        "kernel_mnemonics": dict(sorted(dynamic.items())),
        "tile_ops": tile_ops,
    }


def decode(run_dir, spec):
    """读取 guest 输出的十六进制位模式。spec 是 (名字, 行数, 列数, 位数) 的序列。"""
    run = Path(run_dir)
    report = sim_report(run)
    if report is None:
        raise ValueError("gem5 produced no result.json")
    if not report["passed"] or report["guest_exit_code"] != 0:
        raise ValueError(f"gem5 guest failed: {report}")
    log = (run / "run.log").read_text().splitlines()
    outputs = {}
    for name, rows, cols, digits in spec:
        prefix = name + ":"
        lines = [line[len(prefix):] for line in log if line.startswith(prefix)]
        words = [line.split(",") for line in lines]
        if len(words) != rows or any(len(row) != cols for row in words):
            raise ValueError(f"{name}: incomplete output ({len(words)} rows, expected {rows}x{cols})")
        if any(not re.fullmatch(r"[0-9a-fA-F]{%d}" % digits, word) for row in words for word in row):
            raise ValueError(f"{name}: invalid output word")
        (run / f"{name}.hex").write_text("\n".join(lines) + "\n")
        outputs[name] = words
    return outputs


def drop_trace(run_dir):
    """计量之后删除指令跟踪，避免占满磁盘。"""
    (Path(run_dir) / "m5out" / "exec.log").unlink(missing_ok=True)
