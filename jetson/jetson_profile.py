"""Replay every recorded edge-tool call on the Jetson and record its on-device service time.

Each episode is replayed in its recorded order with the same frame and arguments, so tools that depend on
earlier calls (go_analyze after read_board, plan_path after estimate_depth) see the same edge state as in
the trace. Output: one JSON line per episode with the server and Jetson service time of every call.

Usage (on the Jetson, from the code directory):
  HF_HOME=$QS_HOME/hf ../venv/bin/python jetson_profile.py --katago '{...}' --out ../jetson_profile.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.edge_tools import EdgeTools, Session  # noqa: E402

TASKS = ("object", "gomoku", "go", "navigation")


def clear_katago_cache(kg):
    """Send the analysis-engine clear_cache action and wait for its acknowledgement."""
    with kg.lock:
        kg.proc.stdin.write(json.dumps({"id": "clear_cache", "action": "clear_cache"}) + "\n")
        kg.proc.stdin.flush()
        while True:
            line = kg.proc.stdout.readline()
            if not line:
                raise RuntimeError("katago exited")
            if json.loads(line).get("id") == "clear_cache":
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--data", default=os.environ.get("QS_DATA", os.path.expanduser("~/queuespec/data")))
    ap.add_argument("--src-prefix", default=os.environ.get("QS_SRC_PREFIX", ""),
                    help="prefix of image paths written on the trace machine, replaced by --data")
    ap.add_argument("--out", default="../jetson_profile.jsonl")
    ap.add_argument("--katago", default="")
    ap.add_argument("--yolo", default="weights/yolo11s.pt")
    ap.add_argument("--limit", type=int, default=0, help="episodes per trace file, 0 = all")
    ap.add_argument("--tasks", default=",".join(TASKS), help="only replay episodes of these tasks")
    ap.add_argument("--clear-cache", action="store_true",
                    help="clear the KataGo NN cache before every episode, so boards seen in other traces stay cold")
    a = ap.parse_args()

    recs = {}
    for task in TASKS:
        for r in json.load(open(os.path.join(a.data, task, "index.json"))):
            if a.src_prefix:
                r["image"] = r["image"].replace(a.src_prefix, a.data)
            recs[r["id"]] = r
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            d = json.loads(line)
            done.add((d["trace"], d["id"]))

    t_load = time.perf_counter()
    tools = EdgeTools(device="cuda:0", katago=json.loads(a.katago) if a.katago else None, yolo=a.yolo)
    print(f"tools loaded in {time.perf_counter() - t_load:.1f} s", flush=True)

    n_calls = 0
    t0 = time.perf_counter()
    with open(a.out, "a") as f:
        for p in sorted(glob.glob(os.path.join(a.traces, "*", "*.jsonl"))):
            tag = os.path.basename(os.path.dirname(p))
            n_ep = 0
            for line in open(p):
                e = json.loads(line)
                if "error" in e or (tag, e["id"]) in done:
                    continue
                if e["task"] not in a.tasks.split(","):
                    continue
                if a.limit and n_ep >= a.limit:
                    break
                if a.clear_cache and tools.katago is not None:
                    clear_katago_cache(tools.katago)
                n_ep += 1
                calls = e.get("steps") if e.get("mode") == "plan" else e.get("turns")
                rec = recs[e["id"]]
                sess = Session(rec["image"], rec.get("to_play"))
                out = []
                for i, t in enumerate(calls or []):
                    if "tool_service" not in t:
                        continue
                    res, dt, pool = tools.run(sess, t["action"], t.get("args"))
                    same = None
                    if "result" in t:
                        same = json.dumps(res)[:600] == t["result"]
                    out.append({"i": i, "sig": t["sig"], "pool": pool, "server": t["tool_service"],
                                "jetson": dt, "same": same})
                    n_calls += 1
                f.write(json.dumps({"trace": tag, "id": e["id"], "task": e["task"], "calls": out}) + "\n")
                f.flush()
            print(f"{tag}/{os.path.basename(p)}: {n_ep} episodes, {n_calls} calls so far, "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    print("PROFILE_DONE", n_calls, flush=True)


if __name__ == "__main__":
    main()
