"""Check the edge model of the simulator on the Jetson: does the GPU behave as one server, and do CPU tools
slow GPU tools down? Each worker is a separate process with its own models, as in a multi-process runtime.

Modes, each for --secs seconds:
  solo-<tool>        one process loops one tool
  gpu-pair           detect_objects and estimate_depth loop in two processes at once
  gpu+cpu            detect_objects loops while two processes loop gomoku_best_move
Prints per-call latency and throughput; JSON summary to --out.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA = os.environ.get("QS_DATA", os.path.expanduser("~/queuespec/data"))
SRC_PREFIX = os.environ.get("QS_SRC_PREFIX", "")


def worker(tool, secs, q, start_evt):
    from tools.edge_tools import EdgeTools, Session
    if tool in ("detect_objects", "estimate_depth"):
        tools = EdgeTools(device="cuda:0", yolo="weights/yolo11s.pt")
        img = sorted(os.listdir(os.path.join(DATA, "navigation")))[0]
        sess = Session(os.path.join(DATA, "navigation", img))
        args = {"classes": ["person", "chair"]} if tool == "detect_objects" else {}
    else:
        from tools import edge_tools as et
        tools = None
        idx = json.load(open(os.path.join(DATA, "gomoku", "index.json")))
        img = idx[0]["image"].replace(SRC_PREFIX, DATA) if SRC_PREFIX else idx[0]["image"]
        sess = et.Session(img, "black")
        import cv2
        sess.board, sess.game = et.read_board_cv(cv2.imread(img), 15), "gomoku"
    q.put(("ready", tool))
    start_evt.wait()
    lat, t_end = [], time.perf_counter() + secs
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        if tools is not None:
            getattr(tools, "_" + tool)(sess, args)
            tools._sync()
        else:
            from tools import edge_tools as et
            et.gomoku_search(sess.board.copy(), 1)
        lat.append(time.perf_counter() - t0)
    q.put(("done", tool, lat))


def run(mode, tools, secs):
    q, evt = mp.Queue(), mp.Event()
    ps = [mp.Process(target=worker, args=(t, secs, q, evt)) for t in tools]
    for p in ps:
        p.start()
    for _ in ps:
        q.get()
    time.sleep(1.0)
    evt.set()
    res = {}
    for _ in ps:
        _, tool, lat = q.get()
        key = tool if tool not in res else tool + "#2"
        res[key] = {"n": len(lat), "mean_ms": 1e3 * sum(lat) / len(lat), "per_s": len(lat) / secs}
    for p in ps:
        p.join()
    print(mode, json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    mp.set_start_method("spawn")
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=20)
    ap.add_argument("--out", default="../jetson_contention.json")
    a = ap.parse_args()
    out = {
        "solo-detect": run("solo-detect", ["detect_objects"], a.secs),
        "solo-depth": run("solo-depth", ["estimate_depth"], a.secs),
        "solo-gomoku": run("solo-gomoku", ["gomoku_best_move"], a.secs),
        "gpu-pair": run("gpu-pair", ["detect_objects", "estimate_depth"], a.secs),
        "gpu+cpu": run("gpu+cpu", ["detect_objects", "gomoku_best_move", "gomoku_best_move"], a.secs),
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print("CONTENTION_DONE")
