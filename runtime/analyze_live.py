"""Summarize live runtime runs and compare them with the simulator.

usage: python -m runtime.analyze_live ../live/n8_Cloud-only.jsonl ../live/n8_QueueSpec+2hop.jsonl ...
Prints one row per run: latency, tokens, pre-issue, hit rate, equivalence, GPU use, board power, and the
mean cloud-turn latency of committed requests (to separate provider drift from runtime behavior).
"""
import json
import os
import re
import sys

import numpy as np


def power(path):
    v = [int(m.group(1)) for l in open(path) for m in [re.search(r"VDD_IN (\d+)mW", l)] if m] if os.path.exists(path) else []
    return (np.mean(v) / 1e3, np.percentile(v, 95) / 1e3) if v else (float("nan"), float("nan"))


rows = []
for p in sys.argv[1:]:
    lines = [json.loads(l) for l in open(p)]
    s, qs = lines[0]["summary"], lines[1:]
    warm = 0.1 * s["duration"]
    done = [q for q in qs if q["done"] and not q["error"] and q["t_arr"] >= warm]
    lat = np.array([q["latency"] for q in done])
    turn = [r["api_latency"] for q in done for r in q["requests"] if r["committed"] and r["api_latency"]]
    tag = os.path.basename(p)[:-6]
    pw = power(os.path.join(os.path.dirname(p), "tegra_" + tag + ".log"))
    rows.append({"run": tag, "n": len(done), "errors": s["errors"], "mean": lat.mean(), "p50": np.median(lat),
                 "p95": np.percentile(lat, 95), "turn_lat": float(np.mean(turn)),
                 "turns": np.mean([sum(r["committed"] for r in q["requests"]) for q in done]),
                 "tok_q": s["tokens_per_query"], "waste_tok_q": s["wasted_tokens_per_query"],
                 "preissue_q": s["pre_issued_per_query"], "hit": s["spec_hit_rate"], "equiv": s["equivalent"],
                 "util_gpu": s["util_gpu"], "waste_gpu_min": s["wasted_gpu_per_min"], "power_w": pw[0],
                 "power_p95_w": pw[1], **{f"mean_{t}": s.get(f"lat_mean_{t}") for t in ("object", "gomoku", "go", "navigation")}})

keys = ["run", "n", "errors", "mean", "p50", "p95", "turn_lat", "turns", "tok_q", "waste_tok_q", "preissue_q", "hit",
        "equiv", "util_gpu", "waste_gpu_min", "power_w", "power_p95_w", "mean_object", "mean_gomoku", "mean_go",
        "mean_navigation"]
print("\t".join(keys))
for r in rows:
    print("\t".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys))
if rows and rows[0]["run"].endswith("Cloud-only"):
    base = rows[0]["mean"]
    for r in rows[1:]:
        print(f"{r['run']}: {100 * (1 - r['mean'] / base):.1f}% lower mean latency than cloud-only")
json.dump(rows, open(os.path.join(os.path.dirname(sys.argv[1]), "live_summary.json"), "w"), indent=1, default=float)
