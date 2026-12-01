"""Write traces_jetson/: the recorded traces with every tool service time replaced by its Jetson measurement.

The server time is kept as tool_service_server. Also writes jetson_tool_stats.json with per-tool statistics.
Usage (from the repository root):
  python jetson/make_jetson_traces.py jetson/raw/jetson_profile.jsonl,jetson/raw/jetson_profile_go.jsonl traces traces_jetson
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

prof_paths, src, dst = sys.argv[1:4]
prof = {}
# Comma-separated profiles; a later file overrides earlier episodes (the cold-cache Go re-profile).
for prof_path in prof_paths.split(","):
    for line in open(prof_path):
        d = json.loads(line)
        prof[(d["trace"], d["id"])] = {c["i"]: c for c in d["calls"]}

stats = defaultdict(lambda: {"server": [], "jetson": [], "same": []})
missing = replaced = 0
for p in sorted(glob.glob(os.path.join(src, "*", "*.jsonl"))):
    tag = os.path.basename(os.path.dirname(p))
    out_dir = os.path.join(dst, tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, os.path.basename(p)), "w") as f:
        for line in open(p):
            e = json.loads(line)
            if "error" not in e:
                calls = e.get("steps") if e.get("mode") == "plan" else e.get("turns")
                meas = prof.get((tag, e["id"]))
                for i, t in enumerate(calls or []):
                    if "tool_service" not in t:
                        continue
                    c = (meas or {}).get(i)
                    if c is None or c["sig"] != t["sig"]:
                        missing += 1
                        continue
                    t["tool_service_server"] = t["tool_service"]
                    t["tool_service"] = c["jetson"]
                    replaced += 1
                    s = stats[t["sig"].split("(")[0]]
                    s["server"].append(c["server"])
                    s["jetson"].append(c["jetson"])
                    if c["same"] is not None:
                        s["same"].append(bool(c["same"]))
            f.write(json.dumps(e) + "\n")

summary = {}
for tool, s in sorted(stats.items()):
    j, sv = np.array(s["jetson"]), np.array(s["server"])
    summary[tool] = {"n": int(len(j)), "jetson_mean_ms": 1e3 * j.mean(), "jetson_p50_ms": 1e3 * np.median(j),
                     "jetson_p95_ms": 1e3 * np.percentile(j, 95), "server_mean_ms": 1e3 * sv.mean(),
                     "ratio": float(j.mean() / max(1e-12, sv.mean())),
                     "same_output": (float(np.mean(s["same"])) if s["same"] else None)}
json.dump({"replaced": replaced, "missing": missing, "tools": summary},
          open(os.path.join(dst, "jetson_tool_stats.json"), "w"), indent=1)
print("replaced", replaced, "missing", missing)
for tool, v in summary.items():
    print(f"{tool:18s} n={v['n']:5d} jetson mean {v['jetson_mean_ms']:8.1f} p50 {v['jetson_p50_ms']:8.1f} "
          f"p95 {v['jetson_p95_ms']:8.1f} ms | server {v['server_mean_ms']:8.1f} ms | ratio {v['ratio']:.2f} "
          f"| same {v['same_output']}")
