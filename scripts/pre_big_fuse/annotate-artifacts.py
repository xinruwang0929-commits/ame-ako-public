"""为当前运行的原始 IR 和反汇编添加中文阅读注释。"""
from pathlib import Path
import re
import sys


# 匹配实际运算或指令助记符。SSA 编号、寄存器号和地址可能随工具版本改变。
MAPPING = (
    ("ame.acquire", "源文件的 ame.acquire 映射到所有权请求。后续按返回值最低位分流。"),
    ("msettyp", "源文件的 ame.msettyp 使用 FP32 RNE 描述符配置矩阵。"),
    ("mls.rm", "三次 ame.mls.rm 依次读取归一化输入、scale 与 bias。"),
    ("mmul.ew", "ame.mmul.ew 对 tile 逐元素计算 normalized × scale。"),
    ("madd.ew", "ame.madd.ew 对乘积逐元素加 bias，得到三种分支的仿射值。"),
    ("mss.rm", "ame.mss.rm 将仿射值写到共享的栈 tile，随后由标量路径读取。"),
    ("ame.release", "所有 token 计算完才执行 ame.release。获取失败直接返回状态 1。"),
)

GUIDES = {
    "01_ame_lowered.mlir": ("//", [
        (r"^module", "00 → 01：buddy-opt --lower-ame 把 AME 操作变成 llvm.call_intrinsic。循环和缓冲区仍由 SCF/MemRef 表达。"),
        (r"func.func private @normalize_axis", "Sinkhorn 的行列求和、除法还在普通 SCF/Arith 中。"),
        (r"llvm.intr.sqrt", "RMS 是分片平方和除以 4H，加 epsilon 后再开方取倒数。"),
        (r"math.exp", "这里开始是 comb 的稳定行 softmax。后面另一处 math.exp 供 pre/post 的 sigmoid 使用。"),
        (r"func.call @normalize_axis", "先完成首轮列归一化。其后的循环每轮做一次行归一化和一次列归一化。"),
        (r"arith.extui .*i16", "隐层混合使用 BF16 位模式扩展成 FP32，按四个通道累加，最后舍入回 BF16。"),
    ]),
    "02_llvm.mlir": ("//", [
        (r"^module", "01 → 02：通用 MLIR 转换展开描述符、地址计算、循环与分支，得到 LLVM 方言。"),
        (r"llvm.func @expf", "math.exp 降为 expf 声明，实现由 C 驱动提供。"),
        (r"llvm.func @pre_big_fuse", "八个 ranked memref 展开成指针、偏移、维度和步长等字段。"),
        (r"llvm.intr.sqrt", "sqrt intrinsic 和后续 fdiv 实现原算子的 RMS 倒数。"),
        (r"llvm.call @expf", "comb 的 subtract-max 指数计算。独立的另一个 expf 调用点负责 pre/post sigmoid。"),
        (r"llvm.call @normalize_axis", "这里是首轮列归一化。后面两处调用点位于剩余九轮的循环体内。"),
        (r"llvm.zext .*i16", "残差按 BF16 原始位模式读入，经位运算转为 FP32。"),
        (r"llvm.func @_mlir_ciface", "C 包装解包八个 memref 描述符，调用算子本体。比较热循环时可单独核算这部分。"),
    ]),
    "kernel.ll": (";", [
        (r"^; ModuleID", "02 → kernel.ll：buddy-translate 将 LLVM 方言翻译为 LLVM IR。块参数在这里表现为 phi。"),
        (r"^define void @normalize_axis", "Sinkhorn 普通行/列归一化的标量子函数。"),
        (r"^define i32 @pre_big_fuse", "算子本体。查看 phi 和回边可以定位 token、分片、列组和归一化循环。"),
        (r"call.*@llvm.sqrt.f32", "RMS 使用标准 LLVM sqrt intrinsic。交由 RISC-V 后端生成标量开方。"),
        (r"call.*@expf", "comb 的标量 expf 调用点。另一个调用点在 pre/post 路径。"),
        (r"call.*@normalize_axis", "循环外首轮列归一化一次，九轮循环内各做一次行和列归一化。"),
        (r"zext i16", "BF16 先扩展原始位模式并左移 16 位，然后 reinterpret 为 f32。"),
        (r"^define i32 @_mlir_ciface", "由 llvm.emit_c_interface 生成的包装，与 C 驱动的描述符结构对应。"),
        (r"^declare.*@llvm.riscv.ztt", "以下 Ztt declare 记录签名。应查看函数内的 call 位置和循环次数来估计开销。"),
    ]),
    "kernel.dis": ("#", [
        (r"<pre_big_fuse>:", "最终 ELF 的算子反汇编。各行依次给出地址、机器编码、助记符和操作数。"),
        (r"\tfsqrt\.s\b", "标量 RMS：LLVM 的 sqrt.f32 生成 fsqrt.s，后续除法取倒数。"),
        (r"\tmgettyp\b", "出现 mgettyp、mss.1r、mls.1r、额外 msettyp 与 amestatus 访问时，检查 LLVM 后端的矩阵寄存器保存/恢复路径。对应的 IR 里只有显式的原始 Ztt intrinsic。"),
        (r"<expf>", "标量 expf 调用。结合控制流区分 Sinkhorn 的 softmax 和 pre/post 的 sigmoid。"),
    ]),
}

COMPARE = (
    "比较自动生成版时先固定分片数、形状、Sinkhorn 轮数、浮点规则和 LLVM 版本。",
    "先在 AME Dialect 对照分片/列组循环、打包填零和 tile 搬运，再看 LLVM IR 的地址、分支与重复载入。",
    "如果额外保存/恢复只在反汇编出现，应查后端。比较所在循环及动态次数，避免只数文本行数。",
)


def annotate(path, prefix, anchors):
    original = path.read_bytes()
    if f"{prefix} 中文阅读说明".encode() in original:
        return
    lines = original.decode().splitlines(keepends=True)
    additions = {0: ["中文阅读说明", *COMPARE]}
    for pattern, comment in anchors:
        index = next((i for i, line in enumerate(lines) if re.search(pattern, line)), None)
        if index is None:
            # 优化版消除了 mgettyp 及配套的栈保存和恢复序列。
            if pattern == r"\tmgettyp\b":
                continue
            raise SystemExit(f"{path.name}: missing annotation anchor {pattern}")
        additions.setdefault(index, []).append(comment)
    result = []
    unchanged_indices = []
    for i, line in enumerate(lines):
        indent = "" if prefix == "#" else line[:len(line) - len(line.lstrip())]
        result.extend(f"{indent}{prefix} {note}\n" for note in additions.get(i, ()))
        unchanged_indices.append(len(result))
        result.append(line)
    assert "".join(result[i] for i in unchanged_indices).encode() == original
    path.write_bytes("".join(result).encode())


def main():
    run = Path(sys.argv[1])
    for name, (prefix, anchors) in GUIDES.items():
        mode = {
            "//": r'llvm.call_intrinsic "llvm\.riscv\.ztt\.',
            ";": r'\bcall .*@llvm\.riscv\.ztt\.',
            "#": r'\t',
        }[prefix]
        end = {"//": '"', ";": r"(?:\.|\()", "#": r"(?:\t|\s*$)"}[prefix]
        mapping = [(mode + re.escape(op) + end, comment) for op, comment in MAPPING]
        if name == "kernel.ll":
            mapping.append((r"call.*@llvm.riscv.ztt.msettyp",
                            "名称中的 triscv.ztt.matrix_f32_4_4t 是矩阵重载类型后缀。"))
        if name in ("01_ame_lowered.mlir", "02_llvm.mlir", "kernel.ll"):
            # 基线显式配置一次，复用 tile 的版本配置三个载入目标各一次。
            config_pattern = re.compile(mode + "msettyp" + end)
            count = sum(bool(config_pattern.search(line)) for line in (run / name).read_text().splitlines())
            mapping.append((mode + "mss" + r"\.rm" + end,
                            f"每轮列组体显式配置 {count} 次，三次载入、一次乘、一次加、一次存储。每个 token 执行三轮。"))
        annotate(run / name, prefix, anchors + mapping)


if __name__ == "__main__":
    main()
