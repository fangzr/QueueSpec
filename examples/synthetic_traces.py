"""Write synthetic agent traces so the simulator, the policies and the demos run without API keys or data.

The traces use the same JSONL schema as agent/run_agent.py writes (one ReAct episode per line), but every
latency, token count and tool sequence below is an illustrative assumption, not a measurement from the paper.
Use them to check an installation, read the code paths, or render the demo animations. To reproduce the paper,
collect real traces with run_traces.sh instead.

usage: python examples/synthetic_traces.py --out examples/traces --model synthetic --episodes 120
"""
from __future__ import annotations

import argparse
import json
import os
import random

# Tool sequences per task with their relative frequency. Most episodes follow the dominant sequence, which is
# what makes the next tool call predictable; the minority sequences produce mispredictions.
SEQUENCES = {
    "object": [(0.70, ["detect_objects(<T>)"]),
               (0.20, ["detect_objects(<T>)", "estimate_depth()"]),
               (0.10, ["estimate_depth()", "detect_objects(<T>)"])],
    "gomoku": [(0.85, ["read_board(gomoku)", "gomoku_best_move()"]),
               (0.15, ["read_board(gomoku)"])],
    "go": [(0.85, ["read_board(go)", "go_analyze()"]),
           (0.15, ["read_board(go)", "go_analyze()", "go_analyze()"])],
    "navigation": [(0.60, ["estimate_depth()", "plan_path()"]),
                   (0.30, ["estimate_depth()", "detect_objects(chair,person)", "plan_path()"]),
                   (0.10, ["detect_objects(chair,person)", "estimate_depth()", "plan_path()"])],
}
# Illustrative mean edge service time in seconds of each tool (lognormal around these values).
SERVICE = {"detect_objects": 0.12, "estimate_depth": 0.30, "read_board": 0.05, "gomoku_best_move": 0.40,
           "go_analyze": 1.10, "plan_path": 0.01}
TARGETS = ["cup", "bottle", "book", "remote", "laptop", "keyboard"]


def query(task, target, player):
    if task == "object":
        return f"Where is the {target}? Tell me which side and roughly how far."
    if task == "gomoku":
        return f"We are playing Gomoku and I play {player}. Where should I play next?"
    if task == "go":
        return f"I am playing Go as {player}. What is a good next move, and who is ahead?"
    return "I want to keep walking forward. Is the way ahead clear, and which way should I go?"


def episode(task, i, rng):
    target, player = rng.choice(TARGETS), rng.choice(["black", "white"])
    r, acc = rng.random(), 0.0
    for w, seq in SEQUENCES[task]:
        acc += w
        if r <= acc:
            break
    turns = []
    for k, tpl in enumerate(seq):
        sig = tpl.replace("<T>", target)
        tool = sig.split("(")[0]
        # The first turn carries the image, so it is slower; later turns are text only.
        lat = rng.lognormvariate(0.0, 0.25) * (4.0 if k == 0 else 2.2)
        svc = rng.lognormvariate(0.0, 0.2) * SERVICE[tool]
        turns.append({"latency": round(lat, 4), "action": tool, "sig": sig, "tool_service": round(svc, 4),
                      "usage": {"total_tokens": 1800 if k == 0 else 900 + 150 * k}})
    turns.append({"latency": round(rng.lognormvariate(0.0, 0.25) * 2.0, 4), "action": "answer", "sig": "answer",
                  "usage": {"total_tokens": 700 + 150 * len(seq)}})
    return {"id": f"{task}_{i:03d}", "task": task, "model": "synthetic", "mode": "react",
            "query": query(task, target, player), "image_bytes": 60000, "turns": turns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/traces")
    ap.add_argument("--model", default="synthetic")
    ap.add_argument("--episodes", type=int, default=120, help="episodes per task")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    d = os.path.join(a.out, a.model)
    os.makedirs(d, exist_ok=True)
    for task in SEQUENCES:
        with open(os.path.join(d, f"{task}.jsonl"), "w") as f:
            for i in range(a.episodes):
                f.write(json.dumps(episode(task, i, rng)) + "\n")
    print(f"wrote {len(SEQUENCES) * a.episodes} synthetic episodes to {d}")


if __name__ == "__main__":
    main()
