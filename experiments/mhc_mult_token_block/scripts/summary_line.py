"""打印一行评测结果摘要（合计 ticks 和通过数），供 cycle.sh 写进提交标题。"""
import json
import sys

report = json.load(open(sys.argv[1]))
done = sum(case["status"] == "pass" for case in report["cases"])
total = report["kernel_ticks_total"]
if total is None:
    print(f"not all cases passed ({done}/{len(report['cases'])})")
else:
    print(f"{total:,} ticks, {done}/{len(report['cases'])} pass")
