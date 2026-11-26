#!/bin/bash
# Benchmark wrapper with trajectory tracking for pre_big_fuse
# Usage: bash scripts/pre_big_fuse/bench.sh <label> <candidate.mlir> [parent-suite.json] [parent-label]
#   label              baseline | iter-N | final   (iteration labels must match iter-N)
#   candidate          MLIR file evaluated by the user-provided validator
#   parent-suite.json  trajectory suite.json of the parent version (default: the baseline run)
#   parent-label       name of the parent recorded in meta.json (default: baseline)
set -eo pipefail
cd "$(dirname "$0")/../.."

LABEL="${1:?usage: bash scripts/pre_big_fuse/bench.sh <label> <candidate.mlir> [parent-suite.json] [parent-label]}"
CANDIDATE="${2:?usage: bash scripts/pre_big_fuse/bench.sh <label> <candidate.mlir> [parent-suite.json] [parent-label]}"
PARENT_SUITE="${3:-}"
PARENT_LABEL="${4:-}"
# User-provided evaluation: run exactly this command, with only the candidate path substituted.
PY=/mnt/d/01work/agent/wsl-env/.venv/bin/python
SUITE=outputs/pre_big_fuse/comparison/suite.json
DIS=outputs/pre_big_fuse/comparison/candidate/kernel.dis
FAILED_LOG=outputs/pre_big_fuse/comparison/.candidate.failed/pipeline.log
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TRAJ_DIR="trajectory/pre_big_fuse/${TIMESTAMP}_${LABEL}"
mkdir -p "$TRAJ_DIR"
touch "$TRAJ_DIR/.start"

# --- Bench command ---
# Run benchmark without exiting on failure — we need trajectory even for failed runs
set +e
"$PY" scripts/pre_big_fuse/validate-pre-big-fuse.py --candidate "$CANDIDATE" 2>&1 | tee "$TRAJ_DIR/output.txt"
BENCH_EXIT=${PIPESTATUS[0]}
set -e
# --- End bench command ---

# --- Trajectory ---
cp -- "$CANDIDATE" "$TRAJ_DIR/"
# suite.json is rewritten by every run that reaches the end, so keep this run's copy
# and only use it when this run is the one that wrote it.
[ -f "$SUITE" ] && [ "$SUITE" -nt "$TRAJ_DIR/.start" ] && cp -- "$SUITE" "$TRAJ_DIR/suite.json"
# Disassembly of the last simulated case (evidence for tile-copies and spills).
[ -f "$DIS" ] && [ "$DIS" -nt "$TRAJ_DIR/.start" ] && cp -- "$DIS" "$TRAJ_DIR/kernel.dis"
# A failed pipeline keeps its log here; keep the tail to identify the failing stage.
[ -f "$FAILED_LOG" ] && [ "$FAILED_LOG" -nt "$TRAJ_DIR/.start" ] && tail -n 80 "$FAILED_LOG" > "$TRAJ_DIR/failed-pipeline.tail.log" || true

# --- Result snapshot ---
# The next evaluation rewrites suite.json, so keep this run's copy and print the
# per-case kernel_ticks table right away: against the parent and against the original.
"$PY" -B - "$LABEL" "$CANDIDATE" "$BENCH_EXIT" "$TRAJ_DIR" "$PARENT_SUITE" "$PARENT_LABEL" <<'PY_SUM'
import hashlib
import json
import sys
from pathlib import Path

label, candidate, code, traj, parent, parent_label = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], sys.argv[6])
digest = hashlib.sha256(Path(candidate).read_bytes()).hexdigest()
print(f"BENCH_EXIT={code} label={label} candidate={candidate} sha256={digest[:16]}")
print(f"Trajectory saved to: {traj}")
snapshot = traj / "suite.json"
if not snapshot.is_file():
    print("SUMMARY: no suite.json — the evaluation aborted before writing results (see output.txt)")
    (traj / "meta.json").write_text(json.dumps(
        {"label": label, "candidate": candidate, "sha256": digest, "exit_code": code,
         "parent_label": parent_label or None, "parent_suite": parent or None,
         "completed_cases": 0}, indent=2) + "\n")
    sys.exit(0)

run = json.loads(snapshot.read_text())
cases = run["cases"]
done = [c for c in cases if "kernel_ticks" in c]


def load(path):
    path = Path(path)
    if path.is_file() and path.resolve() != snapshot.resolve():
        return {c["id"]: c.get("kernel_ticks") for c in json.loads(path.read_text())["cases"]}
    return {}


bases = sorted(Path("trajectory/pre_big_fuse").glob("*_baseline"))
base = load(bases[-1] / "suite.json") if bases and label != "baseline" else {}
parent_ticks = load(parent) if parent else base
if label == "baseline":
    parent_ticks, parent_label = {}, None

print(f"SUMMARY: passed={run['passed']} exit={code} cases={len(cases)} "
      f"completed_cases={len(done)}/{len(cases)} total_ticks={run.get('kernel_ticks_total')}")

hdr = f"{'case':30s} {'tok':>3s} {'status':11s} {'cand_ticks':>12s}"
if parent_ticks:
    hdr += f" {'parent_ticks':>12s} {'d_parent':>9s}"
if base:
    hdr += f" {'base_ticks':>12s} {'d_base':>9s}"
print(hdr)
total = 0
regressions_parent, regressions_base = [], []
for c in cases:
    ticks = c.get("kernel_ticks")
    line = f"{c['id']:30s} {c['tokens']:3d} {c['status']:11s} {str(ticks if ticks is not None else 'N/A'):>12s}"
    if ticks is None:
        print(line)
        continue
    total += ticks
    if parent_ticks and c["id"] in parent_ticks and parent_ticks[c["id"]]:
        d = ticks - parent_ticks[c["id"]]
        line += f" {parent_ticks[c['id']]:12d} {d:+9d}"
        if d > 0:
            regressions_parent.append(f"{c['id']}({c['tokens']}) +{d}")
    if base and c["id"] in base and base[c["id"]]:
        d = ticks - base[c["id"]]
        line += f" {base[c['id']]:12d} {d:+9d}"
        if d > 0:
            regressions_base.append(f"{c['id']}({c['tokens']}) +{d}")
    print(line)
print(f"TOTAL_CANDIDATE_TICKS={total}")


def pct(a, b):
    return f"{(a - b) / b * 100:+.2f}%"


comparisons = {}
if parent_ticks:
    pt = sum(parent_ticks.get(c["id"], 0) for c in done if parent_ticks.get(c["id"]))
    if pt:
        comparisons["parent"] = (pt, pct(total, pt))
if base:
    bt = sum(base.get(c["id"], 0) for c in done if base.get(c["id"]))
    if bt:
        comparisons["baseline"] = (bt, pct(total, bt))
for name, (t, p) in comparisons.items():
    print(f"VS_{name.upper()}: ticks={t} change={p}")
print("PER_CASE_REGRESSIONS_VS_PARENT=" + (", ".join(regressions_parent) if regressions_parent else "none"))
print("PER_CASE_REGRESSIONS_VS_BASE=" + (", ".join(regressions_base) if regressions_base else "none"))

# Failing cases: status, what the oracle or pipeline reported, and the failing stage.
STAGES = (
    ("missing annotation anchor", "annotation anchors"),
    ("Actual test configuration differs", "config check"),
    ("Expected gem5 Atomic SE", "gem5 mode check"),
    ("Unexpected gem5 revision", "gem5 revision check"),
    ("gem5 guest failed", "simulation (guest)"),
    ("non-finite or unwritten output", "host decode"),
    ("expected", "host decode"),
    ("Reference mismatch", "host reference check"),
    ("empty kernel disassembly", "trace measurement"),
    ("expected one call interval", "trace measurement"),
    ("expected a return from", "trace measurement"),
    ("Specify an existing .mlir file", "candidate path"),
    ("error:", "compile"),
)
for c in cases:
    if c["status"] == "pass":
        continue
    detail = ""
    if c.get("error"):
        text = " ".join(c["error"].split())
        stage = next((name for key, name in STAGES if key in text), "pipeline (see output.txt)")
        # Show the first diagnostic line of the pipeline log if there is one.
        marks = [part for part in text.split("Results:") if "error" in part.lower()]
        hint = (" ".join(marks[-1].split())[:400] if marks else text[:400])
        detail = f"{stage}: {hint}"
    else:
        oracle = c.get("oracle", {})
        detail = f"MutaKernel: status={oracle.get('status')} reason={oracle.get('reason')} " \
                 f"mismatches={json.dumps(oracle.get('mismatches'))[:400]}"
    print(f"FAILED {c['id']} ({c['tokens']} tokens): {c['status']} — {detail}")

(traj / "meta.json").write_text(json.dumps(
    {"label": label, "candidate": candidate, "sha256": digest, "exit_code": code,
     "passed": run["passed"], "completed_cases": len(done), "total_ticks": run.get("kernel_ticks_total"),
     "parent_label": parent_label or None, "parent_suite": parent or None,
     "vs": {name: {"ticks": t, "change": p} for name, (t, p) in comparisons.items()}},
    indent=2) + "\n")
PY_SUM

rm -f "$TRAJ_DIR/.start"
exit $BENCH_EXIT
