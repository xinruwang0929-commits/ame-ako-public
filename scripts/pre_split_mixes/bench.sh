#!/bin/bash
# Benchmark wrapper with trajectory tracking
# Usage: bash scripts/pre_split_mixes/bench.sh <label> <candidate.mlir>
#   label      baseline | iter-N | final   (iteration labels must match iter-N)
#   candidate  MLIR file evaluated by the user-provided validator
set -eo pipefail
cd "$(dirname "$0")/../.."

LABEL="${1:?usage: bash scripts/pre_split_mixes/bench.sh <label> <candidate.mlir>}"
CANDIDATE="${2:?usage: bash scripts/pre_split_mixes/bench.sh <label> <candidate.mlir>}"
# User-provided evaluation: run exactly this command, with only the candidate path substituted.
PY=/mnt/d/01work/agent/wsl-env/.venv/bin/python
SUITE=outputs/pre_split_mixes/comparison/suite.json
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# --- Bench command ---
# Run benchmark without exiting on failure — we need trajectory even for failed runs
set +e
"$PY" scripts/pre_split_mixes/validate-pre-split.py --candidate "$CANDIDATE" 2>&1 | tee _bench_output.txt
BENCH_EXIT=${PIPESTATUS[0]}
set -e
# --- End bench command ---

# --- Trajectory ---
if [ -n "$LABEL" ]; then
    TRAJ_DIR="trajectory/pre_split_mixes/${TIMESTAMP}_${LABEL}"
else
    TRAJ_DIR="trajectory/pre_split_mixes/${TIMESTAMP}"
fi
mkdir -p "$TRAJ_DIR"
cp -r solution/pre_split_mixes/*.mlir "$TRAJ_DIR/"
[ -f _bench_output.txt ] && mv _bench_output.txt "$TRAJ_DIR/output.txt"
echo "Trajectory saved to: $TRAJ_DIR"

# --- Result snapshot ---
# The next evaluation deletes and rewrites suite.json, so keep this run's copy
# and print the per-case kernel_ticks table right away.
[ -f "$SUITE" ] && cp "$SUITE" "$TRAJ_DIR/suite.json"
REF_DIR=$(ls -d trajectory/pre_split_mixes/*_baseline 2>/dev/null | tail -n 1 || true)
REF_SUITE=""
[ -n "$REF_DIR" ] && [ -f "$REF_DIR/suite.json" ] && REF_SUITE="$REF_DIR/suite.json"
python3 - "$CANDIDATE" "$BENCH_EXIT" "$TRAJ_DIR/suite.json" "$REF_SUITE" <<'PY_SUM'
import json
import sys
from pathlib import Path

candidate, code, snapshot, reference = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
print(f"BENCH_EXIT={code} candidate={candidate}")
if not snapshot.is_file():
    print("SUMMARY: no suite.json — the evaluation aborted before writing results (see output.txt)")
    sys.exit(0)
run = json.loads(snapshot.read_text())
cases = run["cases"]
print(f"SUMMARY: passed={run['passed']} cases={len(cases)}")
base = {}
if reference and Path(reference).resolve() != snapshot.resolve() and Path(reference).is_file():
    base = {c["id"]: c["candidate_ticks"] for c in json.loads(Path(reference).read_text())["cases"]}
print(f"{'case':34s} {'tok':>3s} {'base_ticks':>12s} {'cand_ticks':>12s} {'delta':>10s} {'b_oracle':>8s} {'c_oracle':>8s}")
total = 0
regressions = []
for c in cases:
    ticks = c["candidate_ticks"]
    total += ticks
    delta = "" if c["id"] not in base else str(ticks - base[c["id"]])
    if c["id"] in base and ticks > base[c["id"]]:
        regressions.append(f"{c['id']}({c['tokens']}) +{ticks - base[c['id']]}")
    print(f"{c['id']:34s} {c['tokens']:3d} {c['baseline_ticks']:12d} {ticks:12d} {delta:>10s} "
          f"{c['baseline_oracle']['status']:>8s} {c['candidate_oracle']['status']:>8s}")
print(f"TOTAL_CANDIDATE_TICKS={total}")
if base:
    base_total = sum(base[c["id"]] for c in cases if c["id"] in base)
    if base_total:
        print(f"BASE_TOTAL_TICKS={base_total} CHANGE={(total - base_total) / base_total * 100:+.2f}%")
print("PER_CASE_REGRESSIONS_VS_BASE=" + (", ".join(regressions) if regressions else "none"))
PY_SUM

exit $BENCH_EXIT
