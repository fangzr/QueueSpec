"""Load agent traces, split train/test, fit the edge predictor and tool service profiles."""
from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

TOOL_OF = lambda sig: sig.split("(")[0]  # noqa: E731


def load_episodes(trace_dir: str, model_tag: str, mode: str = "react"):
    eps = []
    for p in sorted(glob.glob(os.path.join(trace_dir, model_tag, "*.jsonl"))):
        for line in open(p):
            e = json.loads(line)
            if "error" in e or e.get("mode", "react") != mode:
                continue
            if mode == "react":
                if any(t["action"] == "parse_error" for t in e["turns"]):
                    continue
                if not e["turns"] or e["turns"][-1]["action"] != "answer":
                    continue  # unfinished within the turn budget
            eps.append(e)
    return eps


def split(eps, frac=0.5):
    by_task = defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e)
    train, test = [], []
    for task, lst in by_task.items():
        lst.sort(key=lambda e: e["id"])
        k = int(len(lst) * frac)
        train += lst[:k]
        test += lst[k:]
    return train, test


def query_target(e):
    m = re.search(r"Where is the (.+?)\?", e.get("query", ""))
    return m.group(1).lower() if m else None


def template(sig: str, e) -> str:
    """Replace query-specific arguments with placeholders so patterns generalize."""
    t = query_target(e)
    if t and sig.startswith("detect_objects("):
        inner = sig[len("detect_objects("):-1].split(",")
        inner = ["<T>" if c == t else c for c in inner]
        sig = "detect_objects(" + ",".join(sorted(inner)) + ")"
    for side in ("black", "white"):
        if f"({side})" in sig:
            sig = sig.replace(f"({side})", "(<P>)")
    return sig


def instantiate(tpl: str, e) -> str:
    t = query_target(e)
    sig = tpl
    if t and "<T>" in sig:
        inner = [t if c == "<T>" else c for c in sig[len("detect_objects("):-1].split(",")]
        sig = "detect_objects(" + ",".join(sorted(set(inner))) + ")"
    if "<P>" in sig:
        m = re.search(r"\b(black|white)\b", e.get("query", ""))
        sig = sig.replace("<P>", m.group(1) if m else "black")
    return sig


class PatternPredictor:
    """Task-conditioned transition prior P(next action | task, previous action), Laplace-smoothed.

    This is the edge predictor: it runs on the Jetson CPU in well under a millisecond and needs no image.
    """

    def __init__(self, alpha: float = 0.5, top: int = 5):
        self.alpha, self.top = alpha, top
        self.counts = defaultdict(Counter)

    def fit(self, eps):
        for e in eps:
            prev = "<start>"
            for t in e["turns"]:
                tpl = template(t["sig"], e)
                self.counts[(e["task"], prev)][tpl] += 1
                prev = tpl
        return self

    def predict(self, e, prev_tpl: str):
        c = self.counts.get((e["task"], prev_tpl))
        if not c:
            return []
        total = sum(c.values()) + self.alpha * len(c)
        out = [(instantiate(k, e), (v + self.alpha) / total, k) for k, v in c.most_common(self.top)]
        return out  # (signature, probability, template)


def tool_profiles(eps):
    prof = defaultdict(list)
    for e in eps:
        for t in e["turns"]:
            if "tool_service" in t:
                prof[TOOL_OF(t["sig"])].append(t["tool_service"])
    return {k: np.array(v) for k, v in prof.items()}


def predictor_report(pred, eps):
    """Hit@1, Hit@3 and calibration of the predictor on held-out episodes, per task."""
    rows = defaultdict(lambda: {"n": 0, "h1": 0, "h3": 0, "p1": [], "y1": []})
    for e in eps:
        prev = "<start>"
        for t in e["turns"]:
            if t["action"] == "answer":
                break
            cands = pred.predict(e, prev)
            sigs = [c[0] for c in cands]
            r = rows[e["task"]]
            r["n"] += 1
            r["h1"] += bool(sigs[:1] and sigs[0] == t["sig"])
            r["h3"] += t["sig"] in sigs[:3]
            if cands:
                r["p1"].append(cands[0][1])
                r["y1"].append(float(sigs[0] == t["sig"]))
            prev = template(t["sig"], e)
    return rows


class NoisyPredictor:
    """Stress test: with probability eps a plausible wrong signature takes the top rank and inherits the
    original top confidence, so the predictor becomes overconfident rather than merely less accurate."""

    def __init__(self, base: PatternPredictor, eps: float, seed: int = 0):
        self.base, self.eps, self.seed = base, eps, seed
        self.vocab = defaultdict(set)
        for (task, _prev), c in base.counts.items():
            self.vocab[task].update(k for k in c if not k.startswith("answer"))

    def predict(self, e, prev_tpl):
        cands = self.base.predict(e, prev_tpl)
        if not cands or self.eps <= 0:
            return cands
        import hashlib
        h = hashlib.sha1(f"{self.seed}|{e['id']}|{prev_tpl}".encode()).digest()
        u = int.from_bytes(h[:4], "big") / 2**32
        if u >= self.eps:
            return cands
        top_sig, top_p, top_tpl = cands[0]
        others = sorted(t for t in self.vocab[e["task"]] if t != top_tpl)
        if not others or top_sig.startswith("answer"):
            return cands
        wrong_tpl = others[int.from_bytes(h[4:8], "big") % len(others)]
        wrong = (instantiate(wrong_tpl, e), top_p, wrong_tpl)
        return [wrong, (top_sig, top_p * 0.5, top_tpl)] + cands[1:]
