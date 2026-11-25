"""读取 gem5 输出，独立计算 TileLang 公式，并保存完整结果。"""
import json
import math
from pathlib import Path
import re
import struct
import sys


def f32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def sum_f32(values):
    total = 0.0
    for value in values:
        total = f32(total + value)
    return total


def bf16(value):
    bits = int.from_bytes(struct.pack(">f", value), "big")
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def sigmoid(z):
    return f32(1 / f32(1 + f32(math.exp(-z))))


def normalize(matrix, axis, eps):
    # 按行或按列先求和，再使用相同分母更新该行或列。
    for i in range(4):
        coordinates = [(i, j) if axis == 0 else (j, i) for j in range(4)]
        divisor = f32(sum_f32(matrix[r][c] for r, c in coordinates) + eps)
        for r, c in coordinates:
            matrix[r][c] = f32(matrix[r][c] / divisor)


def reference(config):
    # 和 C 驱动共享输入生成规则，计算部分独立按 TileLang 的数学步骤实现。
    splits, tokens, hidden = (config[k] for k in ("splits", "tokens", "hidden"))
    eps = f32(config["eps"])
    profile = config.get("profile", 0)
    scales = ((0.5, -0.75, 1.25), (0.0, 1.5, -0.5), (-1.25, 0.0, 2.0))[profile]
    outputs = {"post_mix": [], "comb_mix": [], "layer_input": []}
    for t in range(tokens):
        residual = [[((t * 7 + k * 5 + h * 3) % 23 - 11) / 16
                     for h in range(hidden)] for k in range(4)]
        sq = [0.0] * splits
        for k, row in enumerate(residual):
            for h, value in enumerate(row):
                split = (k * hidden + h) % splits
                sq[split] = f32(sq[split] + value * value)
        mean = f32(sum_f32(sq) / (4 * hidden))
        rms = f32(1 / f32(math.sqrt(f32(mean + eps))))
        affine = []
        for j in range(24):
            parts = [((s * 5 + t * 13 + j * 3) % 29 - 14) / 32 for s in range(splits)]
            x = f32(sum_f32(parts) * rms)
            scale = scales[min(j // 4, 2)]
            bias = (j % 9 - 4) / 16 if profile == 0 else ((j * (profile + 4) + profile) % 23 - 11) / 8
            affine.append(f32(f32(x * scale) + bias))

        pre = [f32(sigmoid(z) + eps) for z in affine[:4]]
        outputs["post_mix"].append([f32(sigmoid(z) * config["post_mult"]) for z in affine[4:8]])
        cm = []
        for r in range(4):
            row = affine[8 + r * 4:12 + r * 4]
            e = [f32(math.exp(f32(z - max(row)))) for z in row]
            total = sum_f32(e)
            cm.append([f32(f32(v / total) + eps) for v in e])
        normalize(cm, 1, eps)
        for _ in range(config["sinkhorn_repeat"] - 1):
            normalize(cm, 0, eps)
            normalize(cm, 1, eps)
        outputs["comb_mix"].append([value for row in cm for value in row])
        outputs["layer_input"].append([
            bf16(sum_f32(f32(pre[k] * residual[k][h]) for k in range(4)))
            for h in range(hidden)
        ])
    return outputs


def read_words(log, name, tokens, cols, digits):
    prefix = name + ":"
    lines = [line[len(prefix):] for line in log if line.startswith(prefix)]
    words = [line.split(",") for line in lines]
    if len(words) != tokens or any(len(row) != cols for row in words):
        raise SystemExit(f"{name}: expected {tokens} x {cols} values")
    if any(not re.fullmatch(f"[0-9a-fA-F]{{{digits}}}", w) for row in words for w in row):
        raise SystemExit(f"{name}: invalid output word")
    return lines, words


def main():
    run = Path(sys.argv[1])
    config = json.loads((run / "config.json").read_text())
    report = json.loads((run / "m5out/result.json").read_text())
    if not report["passed"] or report["guest_exit_code"] != 0:
        raise SystemExit("gem5 guest failed")
    decode_only = sys.argv[2:] == ["--decode-only"]
    expected = {} if decode_only else reference(config)
    log = (run / "run.log").read_text().splitlines()
    checks = {}
    errors = []
    for name, width, digits in (("post_mix", 4, 8), ("comb_mix", 16, 8),
                                 ("layer_input", config["hidden"], 4)):
        lines, words = read_words(log, name, config["tokens"], width, digits)
        # BF16 位模式补 16 个零后，可以用 FP32 解码成十进制。
        rows = [[struct.unpack(">f", bytes.fromhex(w.ljust(8, "0")))[0]
                 for w in row] for row in words]
        if any(not math.isfinite(value) for row in rows for value in row):
            raise SystemExit(f"{name}: non-finite or unwritten output")
        (run / f"{name}.hex").write_text("\n".join(lines) + "\n")
        (run / f"{name}.csv").write_text(
            "".join(",".join(format(v, ".9g") for v in row) + "\n" for row in rows))
        if decode_only:
            continue
        info = {"shape": [config["tokens"], width], "dtype": "bf16" if digits == 4 else "f32"}
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                ref = expected[name][r][c]
                actual = int(words[r][c], 16) if digits == 4 else value
                equal = actual == ref if digits == 4 else math.isclose(actual, ref, rel_tol=2e-6, abs_tol=2e-7)
                if not equal:
                    errors.append(f"{name}[{r},{c}] got {actual}, expected {ref}")
        if digits == 8:
            info["max_abs_error"] = max(abs(v - ref) for row, ref_row in zip(rows, expected[name])
                                        for v, ref in zip(row, ref_row))
        checks[name] = info
        print(f"{name}: {config['tokens']} x {width} ({info['dtype']})")
    if decode_only:
        return
    report = {"passed": not errors, "outputs": checks, "mismatch_count": len(errors),
              "reference": "host scalar TileLang formula", "fp32_rtol": 2e-6,
              "fp32_atol": 2e-7, "bf16_check": "bitwise", "examples": errors[:8]}
    (run / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise SystemExit(f"Reference mismatch: {errors[0]}")
    print("Host reference comparison passed.")


if __name__ == "__main__":
    main()
