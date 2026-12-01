"""Render the two README demo animations from the simulator itself.

  demo_timeline:  one query under cloud-only execution and under QueueSpec, lane by lane (cloud, edge GPU, edge
                  CPU), showing speculative launches, a pre-issued cloud turn and the verify-before-display barrier.
  demo_wearers:   eight wearers sharing one edge, every query drawn from arrival to answer, both policies driven by
                  the same arrivals.

Both run the real sim/ code on the synthetic traces of examples/synthetic_traces.py, so the timings are
illustrative. Output: docs/demo/<name>.mp4 (H.264) and docs/demo/<name>.gif. Needs ffmpeg on PATH.
usage: python examples/make_demo_videos.py [--traces examples/traces --model synthetic]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim import run_experiments as R  # noqa: E402
from sim.simulator import POOL_OF, Sim  # noqa: E402
from sim.traces import TOOL_OF, PatternPredictor, load_episodes, split, tool_profiles  # noqa: E402

STYLE = os.path.join(ROOT, "plots", "assets", "netsys.mplstyle")
if os.path.exists(STYLE):
    plt.style.use(STYLE)
plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white", "font.size": 11,
                     "hatch.linewidth": 0.6})
TURN_COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
OURS, BASE = "#A93226", "#7F7F7F"
FPS = 20


def setup(traces, model):
    eps = load_episodes(traces, model)
    train, test = split(eps)
    pred = PatternPredictor().fit(train)
    prof = tool_profiles(train)
    window, tokens, depth = R.priors(train, pred, prof, 1.0)
    R.CTX.update(dict(test=test, plan_test=[], pred=pred, prof=prof, window=window, tokens=tokens, depth=depth))
    return test


# ------------------------------------------------------------------ demo 1: one query
def one_query(ep, policy):
    c = R.CTX
    sim = Sim([ep], c["pred"], c["prof"], R.make_policy(policy), 1, 0.05, 1e9, 0, edge_scale=1.0,
              window_prior=c["window"], tasks=(ep["task"],), rate_mult={})
    arrive = sim._arrive

    def once(w):
        arrive(w)
        sim.horizon = -1.0  # a single query

    sim._arrive = once
    sim.run()
    q = sim.queries[0]
    t0 = q.t_arr
    reqs = [dict(k=k, a=r.t_send - t0, b=(r.t_ret - t0) if r.returned else None, pre=r.spec_from is not None,
                 valid=r.valid) for k, lst in q.reqs.items() for r in lst]
    jobs = [dict(k=k, sig=j.sig, pool=j.pool, a=j.t_start - t0, b=j.t_done - t0, spec=j.spec,
                 used=bool(j.authoritative)) for k, lst in q.jobs.items() for j in lst if j.t_start >= 0]
    return dict(latency=q.t_done - t0, reqs=reqs, jobs=jobs)


def pick_episode(test):
    """A Go query whose tool sequence the predictor gets right, so the overlap is easy to follow."""
    cands = [e for e in test if e["task"] == "go" and [t["action"] for t in e["turns"]] ==
             ["read_board", "go_analyze", "answer"]]
    rows = [(e, one_query(e, "Cloud-only"), one_query(e, "QueueSpec+2hop")) for e in cands]
    sav = np.array([co["latency"] - qs["latency"] for _, co, qs in rows])
    return rows[int(np.argmin(np.abs(sav - np.median(sav))))]


def draw_lanes(ax, tl, t, title, color, n_turns):
    # One row per cloud turn, then the two edge pools. Turn k's cloud request and the tool it asks for share a color.
    rows = {("cloud", k): n_turns + 1 - k for k in range(n_turns)}
    rows.update({"gpu": 1.0, "cpu": 0.0})
    ax.clear()
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-0.55, n_turns + 1.55)
    ticks = [rows[("cloud", k)] for k in range(n_turns)] + [1, 0]
    ax.set_yticks(ticks, [f"Cloud turn {k}" for k in range(n_turns)] + ["Edge GPU", "Edge CPU"])
    ax.set_title(title, loc="left", fontsize=12, color=color, fontweight="bold")
    ax.grid(axis="x", linestyle=":", linewidth=0.5, color="0.75")
    ax.axhline(1.5, color="0.6", linewidth=0.6)
    for r in tl["reqs"]:
        if r["b"] is None or r["a"] > t:
            continue
        b, y = min(r["b"], t), rows[("cloud", r["k"])]
        col = TURN_COLORS[r["k"] % 4] if r["valid"] else "0.85"
        ax.add_patch(Rectangle((r["a"], y - 0.3), b - r["a"], 0.6, facecolor=col, edgecolor="0.2", linewidth=0.8,
                               hatch="///" if r["pre"] else None))
        if b - r["a"] > 1.6:
            ax.text((r["a"] + b) / 2, y, "pre-issued" if r["pre"] else "waiting for the VLM", ha="center",
                    va="center", fontsize=9, color="white", fontweight="bold")
    for j in tl["jobs"]:
        if j["a"] > t:
            continue
        b = min(j["b"], t) if j["b"] >= 0 else t
        y, col = rows[j["pool"]], TURN_COLORS[j["k"] % 4]
        w = max(b - j["a"], 0.03)
        ax.add_patch(Rectangle((j["a"], y - 0.3), w, 0.6, facecolor=col if j["used"] else "white",
                               edgecolor=col, linewidth=1.3, linestyle="-" if j["used"] else "--"))
        name = TOOL_OF(j["sig"]) + ("*" if j["spec"] else "")
        if w > 0.8:
            ax.text(j["a"] + w / 2, y, name, fontsize=8.5, ha="center", va="center",
                    color="white" if j["used"] else col)
        else:
            ax.text(j["a"] + w + 0.06, y, name, fontsize=8.5, ha="left", va="center", color="0.2")
    if t >= tl["latency"]:
        ax.axvline(tl["latency"], color=color, linewidth=2)
        right = tl["latency"] > 0.75 * XMAX
        ax.text(tl["latency"] + (-0.1 if right else 0.1), n_turns + 1.45, f"answer on glasses at {tl['latency']:.2f} s",
                color=color, fontsize=10, ha="right" if right else "left", va="top", fontweight="bold")
    elif t < XMAX:
        ax.axvline(t, color="black", linewidth=0.8, linestyle=(0, (2, 2)))


def demo_timeline(test, out):
    global XMAX
    ep, co, qs = pick_episode(test)
    XMAX = co["latency"] * 1.08
    T = co["latency"] + 0.3
    hold = int(2.5 * FPS)
    frames = int(T / 0.1) + hold
    n_turns = len(ep["turns"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.2), sharex=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.08, hspace=0.42)
    fig.suptitle("One Go query: cloud-only execution vs. QueueSpec (simulator, synthetic trace)", fontsize=13)
    fig.legend(handles=[Patch(facecolor=TURN_COLORS[0], edgecolor="0.2", label="cloud turn"),
                        Patch(facecolor=TURN_COLORS[1], edgecolor="0.2", hatch="///", label="pre-issued turn"),
                        Patch(facecolor="white", edgecolor=TURN_COLORS[0], linestyle="--",
                              label="speculative tool, discarded"),
                        Patch(facecolor=TURN_COLORS[0], edgecolor=TURN_COLORS[0], label="tool result used")],
               loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.955))
    fig.text(0.98, 0.01, "* launched speculatively; a result is shown only after the VLM's real call matches it",
             ha="right", va="bottom", fontsize=8.5, color="0.35")

    def frame(i):
        t = min(i * 0.1, T)
        draw_lanes(a1, co, t, "Cloud-only execution", BASE, n_turns)
        draw_lanes(a2, qs, t, "QueueSpec", OURS, n_turns)
        a2.set_xlabel("Time since the wearer asked (s)")
        if i * 0.1 >= T:
            red = 100 * (co["latency"] - qs["latency"]) / co["latency"]
            a2.text(1.0, 1.03, f"latency -{red:.1f}%, same verified answer", transform=a2.transAxes, ha="right",
                    va="bottom", fontsize=11, color=OURS, fontweight="bold")
        return []

    render(fig, frame, frames, out)
    print(f"timeline: {ep['id']}, cloud-only {co['latency']:.2f} s, QueueSpec {qs['latency']:.2f} s")


# ------------------------------------------------------------------ demo 2: eight wearers
def run_wearers(test, policy, n, horizon, seed):
    c = R.CTX
    sim = Sim(test, c["pred"], c["prof"], R.make_policy(policy), n, 0.05, horizon, seed, edge_scale=1.0,
              window_prior=c["window"], rate_mult={"navigation": 4.0})
    sim.run()
    return [(q.wearer, q.t_arr, q.t_done, q.ep["task"]) for q in sim.queries if q.done]


def demo_wearers(test, out, n=8, t0=60.0, span=90.0):
    co = run_wearers(test, "Cloud-only", n, t0 + span + 60, 3)
    qs = run_wearers(test, "QueueSpec+2hop", n, t0 + span + 60, 3)
    task_col = {"object": "#4C72B0", "gomoku": "#DD8452", "go": "#55A868", "navigation": "#8172B2"}
    speed = 6.0  # simulated seconds per video second
    frames = int(span / speed * FPS) + int(2.5 * FPS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.12, wspace=0.08)
    fig.suptitle(f"{n} wearers share one edge: every bar is one query, from question to answer", fontsize=13)
    fig.legend(handles=[Patch(facecolor=v, label=k.capitalize()) for k, v in task_col.items()], loc="upper center",
               ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.93))

    def panel(ax, rows, t, title, color):
        ax.clear()
        ax.set_xlim(t0, t0 + span)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_yticks(range(n), [f"wearer {w + 1}" for w in range(n)])
        ax.set_xlabel("Simulated time (s)")
        ax.grid(axis="x", linestyle=":", linewidth=0.5, color="0.75")
        lat = []
        for w, a, b, task in rows:
            if a > t or b < t0:
                continue
            e = min(b, t)
            ax.add_patch(Rectangle((max(a, t0), w - 0.32), e - max(a, t0), 0.64, facecolor=task_col[task],
                                   edgecolor="0.2", linewidth=0.5, alpha=1.0 if b <= t else 0.55))
            if b <= t and a >= t0:
                lat.append(b - a)
        ax.axvline(t, color="black", linewidth=0.8, linestyle=(0, (2, 2)))
        m = f"{np.mean(lat):.2f} s" if lat else "-"
        ax.set_title(f"{title}   mean latency {m}", loc="left", fontsize=12, color=color, fontweight="bold")

    def frame(i):
        t = min(t0 + i * speed / FPS, t0 + span)
        panel(axes[0], co, t, "Cloud-only", BASE)
        panel(axes[1], qs, t, "QueueSpec", OURS)
        return []

    render(fig, frame, frames, out)


def render(fig, frame, frames, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    anim = FuncAnimation(fig, frame, frames=frames, blit=False)
    anim.save(out + ".mp4", writer=FFMpegWriter(fps=FPS, codec="libx264", bitrate=1800,
                                                extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
              dpi=110)
    plt.close(fig)
    pal = out + "_palette.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".mp4", "-vf",
                    "fps=10,scale=880:-1:flags=lanczos,palettegen=stats_mode=diff", pal], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".mp4", "-i", pal, "-lavfi",
                    "fps=10,scale=880:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                    out + ".gif"], check=True)
    os.remove(pal)
    print("saved", out + ".mp4", out + ".gif")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=os.path.join(ROOT, "examples", "traces"))
    ap.add_argument("--model", default="synthetic")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "demo"))
    a = ap.parse_args()
    test = setup(a.traces, a.model)
    demo_timeline(test, os.path.join(a.out, "demo_timeline"))
    demo_wearers(test, os.path.join(a.out, "demo_wearers"))


if __name__ == "__main__":
    main()
