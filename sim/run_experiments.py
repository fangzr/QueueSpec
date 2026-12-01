"""Run trace-driven multi-wearer experiments for one cloud model.

usage: python -m sim.run_experiments --model tokenhub_glm-5.3-flash --out results \
           --wearers 1,2,4,6,8,12,16 --seeds 5 --scale 4 --rate 0.05
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from multiprocessing import Pool as MPool

import numpy as np
import pandas as pd

from . import policies as P
from .simulator import Sim
from .traces import NoisyPredictor, PatternPredictor, load_episodes, predictor_report, split, template, tool_profiles

CTX = {}


def priors(train, pred, prof, scale, kc=0.5, tau=1.0):
    lat, tok, svc, hit = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for e in train:
        prev = "<start>"
        for k, t in enumerate(e["turns"]):
            lat[(e["task"], k)].append(t["latency"])
            u = t.get("usage") or {}
            tok[(e["task"], k)].append(float(u.get("total_tokens") or 0))
            if "tool_service" in t:
                svc[(e["task"], k)].append(t["tool_service"] * scale)
                c = pred.predict(e, prev)
                hit[(e["task"], k)].append(float(bool(c) and c[0][0] == t["sig"]))
            prev = template(t["sig"], e)
    window = {k: float(np.mean(v)) for k, v in lat.items()}
    tokens = {k: float(np.mean(v)) for k, v in tok.items()}
    depth = {}
    for key, hs in hit.items():
        p1, S, L = float(np.mean(hs)), float(np.mean(svc[key])), window[key]
        nxt = tokens.get((key[0], key[1] + 1), 2000.0)
        d = 0
        if p1 * min(S, L) - tau * (1 - p1) * S > 0:
            d = 1
            if p1 * max(0.0, L - S) - tau * (1 - p1) * kc * nxt / 1000.0 > 0:
                d = 2
        depth[key] = d
    return window, tokens, depth


def make_policy(name):
    c = CTX
    return {
        "Cloud-only": lambda: P.CloudOnly(),
        "SpecActions-top1": lambda: P.SpecActions(1),
        "SpecActions-top3": lambda: P.SpecActions(3),
        "ISP": lambda: P.ISP(),
        "DSP": lambda: P.DSP(c["depth"]),
        "PASTE": lambda: P.PASTE(),
        "SPAgent": lambda: P.SPAgent(),
        "SMC": lambda: P.SMC(),
        "QueueSpec": lambda: P.QueueSpec(twohop=False, tokens=c["tokens"]),
        "QueueSpec+2hop": lambda: P.QueueSpec(twohop=True, tokens=c["tokens"]),
        # Ablations of QueueSpec+2hop.
        "QS2-noQueueTerm": lambda: P.QueueSpec(twohop=True, kq=0.0, tokens=c["tokens"]),
        "QS2-noFloor": lambda: P.QueueSpec(twohop=True, theta0=0.0, de=0.0, tokens=c["tokens"]),
        "QS2-noCloudCost": lambda: P.QueueSpec(twohop=True, kc=0.0, tokens=c["tokens"]),
        "QS2-samePrio": lambda: _same_prio(P.QueueSpec(twohop=True, tokens=c["tokens"])),
        "QS2-noCalib": lambda: P.QueueSpec(twohop=True, calib=False, tokens=c["tokens"]),
        # Token-cost sweep of the two-hop rule (latency versus wasted cloud tokens).
        "QS2-kc0": lambda: P.QueueSpec(twohop=True, kc=0.0, tokens=c["tokens"]),
        "QS2-kc0.1": lambda: P.QueueSpec(twohop=True, kc=0.1, tokens=c["tokens"]),
        "QS2-kc0.25": lambda: P.QueueSpec(twohop=True, kc=0.25, tokens=c["tokens"]),
        "QS2-kc1": lambda: P.QueueSpec(twohop=True, kc=1.0, tokens=c["tokens"]),
        "QS2-kc2": lambda: P.QueueSpec(twohop=True, kc=2.0, tokens=c["tokens"]),
    }[name]()


def _same_prio(p):
    p.spec_prio = 0
    p.name += "-samePrio"
    return p


def plan_to_turns(e):
    """LLMCompiler episode -> pseudo-turns: plan call, sequential tools, final answer call."""
    steps = [s for s in e.get("steps", []) if "tool_service" in s]
    turns = []
    for i, s in enumerate(steps):
        turns.append({"latency": e["plan_latency"] if i == 0 else 0.0, "action": s["action"], "sig": s["sig"],
                      "tool_service": s["tool_service"], "usage": e.get("plan_usage") if i == 0 else {}})
    turns.append({"latency": e["final_latency"] + (0.0 if steps else e["plan_latency"]), "action": "answer",
                  "sig": "answer", "usage": e.get("final_usage") or {}})
    return {**e, "turns": turns}


def run_one(args):
    policy, n, seed, kw = args
    c = CTX
    eps = c["plan_test"] if policy == "LLMCompiler" else c["test"]
    pol = P.CloudOnly() if policy == "LLMCompiler" else make_policy(policy)
    pred = NoisyPredictor(c["pred"], kw["noise"], seed) if kw["noise"] > 0 else c["pred"]
    sim = Sim(eps, pred, c["prof"], pol, n, kw["rate"], kw["horizon"], seed, edge_scale=kw["scale"],
              m_gpu=kw["m_gpu"], m_cpu=kw["m_cpu"], cloud_servers=kw["cloud_servers"],
              window_prior=c["window"], deadline=kw.get("deadline"), rate_mult=kw["rate_mult"],
              dump=kw["dump"] and seed == 0)
    out = sim.run().summary()
    out.update({"policy": policy, "wearers": n, "seed": seed, **{k: v for k, v in kw.items() if k != "deadline"}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--wearers", default="1,2,4,6,8,12,16")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--rate", type=float, default=0.05)
    ap.add_argument("--horizon", type=float, default=1800.0)
    ap.add_argument("--m-gpu", type=int, default=1)
    ap.add_argument("--m-cpu", type=int, default=2)
    ap.add_argument("--cloud-servers", type=int, default=0)
    ap.add_argument("--policies", default="Cloud-only,SpecActions-top1,SpecActions-top3,ISP,DSP,PASTE,SPAgent,SMC,QueueSpec,QueueSpec+2hop,LLMCompiler")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--rate-mult", default='{"navigation": 4.0}')
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()

    eps = load_episodes(a.traces, a.model)
    train, test = split(eps)
    pred = PatternPredictor().fit(train)
    prof = tool_profiles(train)
    window, tokens, depth = priors(train, pred, prof, a.scale)
    plan_eps = load_episodes(a.traces, a.model + "_plan", mode="plan")
    _, plan_test = split([plan_to_turns(e) for e in plan_eps]) if plan_eps else ([], [])
    CTX.update(dict(test=test, plan_test=plan_test, pred=pred, prof=prof, window=window, tokens=tokens, depth=depth))

    os.makedirs(a.out, exist_ok=True)
    rep = predictor_report(pred, test)
    rows = []
    for task, r in rep.items():
        p1, y1 = np.array(r["p1"]), np.array(r["y1"])
        ece = 0.0
        if len(p1):
            bins = np.clip((p1 * 10).astype(int), 0, 9)
            ece = sum(abs(p1[bins == b].mean() - y1[bins == b].mean()) * (bins == b).mean() for b in set(bins))
        rows.append({"model": a.model, "task": task, "decisions": r["n"], "hit1": r["h1"] / max(1, r["n"]),
                     "hit3": r["h3"] / max(1, r["n"]), "ece": ece})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"predictor_{a.model}.csv"), index=False)
    json.dump({"depth": {f"{k[0]}|{k[1]}": v for k, v in depth.items()},
               "window": {f"{k[0]}|{k[1]}": v for k, v in window.items()},
               "n_train": len(train), "n_test": len(test), "n_plan_test": len(plan_test)},
              open(os.path.join(a.out, f"priors_{a.model}.json"), "w"), indent=1)

    kw = dict(rate=a.rate, horizon=a.horizon, scale=a.scale, m_gpu=a.m_gpu, m_cpu=a.m_cpu,
              cloud_servers=a.cloud_servers, model=a.model, tag=a.tag, noise=a.noise,
              rate_mult=json.loads(a.rate_mult), dump=a.dump)
    pols = [p for p in a.policies.split(",") if p != "LLMCompiler" or plan_test]
    jobs = [(p, n, s, kw) for p in pols for n in map(int, a.wearers.split(",")) for s in range(a.seeds)]
    with MPool(a.procs) as mp:
        res = mp.map(run_one, jobs, chunksize=1)
    dumps = [{"policy": r["policy"], "wearers": r["wearers"], "per_query": r.pop("per_query")} for r in res if "per_query" in r]
    if dumps:
        json.dump(dumps, open(os.path.join(a.out, f"perquery_{a.tag}_{a.model}.json"), "w"))
    for r in res:
        r["rate_mult"] = json.dumps(r["rate_mult"])
    df = pd.DataFrame(res)
    path = os.path.join(a.out, f"sim_{a.tag}_{a.model}.csv")
    df.to_csv(path, index=False)
    g = df.groupby(["policy", "wearers"])[["lat_mean", "lat_p95", "wasted_gpu_per_min", "util_gpu",
                                            "spec_hit_rate", "wasted_tokens_per_query"]].mean().round(3)
    print(path)
    print(g.to_string())


if __name__ == "__main__":
    main()
