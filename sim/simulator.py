"""Trace-driven discrete-event simulator: N AI-glasses wearers share one edge (GPU and CPU pools)
and call a cloud VLM whose per-turn latencies, actions and tool service times come from real traces.

Speculation follows verify-before-display: a speculative tool result or a pre-issued next cloud turn
is used only when the authoritative action matches its canonical signature exactly, so every policy
commits the same answer as cloud-only execution of the same trace.
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .traces import TOOL_OF, template

POOL_OF = {"detect_objects": "gpu", "estimate_depth": "gpu", "go_analyze": "gpu",
           "read_board": "cpu", "gomoku_best_move": "cpu", "plan_path": "cpu"}


@dataclass(eq=False)
class Request:
    q: "Query"
    k: int
    t_send: float
    spec_from: "Job | None"
    t_ret: float = -1.0
    returned: bool = False
    valid: bool = True
    confirmed: bool = False


@dataclass(eq=False)
class Job:
    jid: int
    q: "Query"
    k: int
    sig: str
    pool: str
    service: float
    prio: int
    spec: bool
    t_enq: float
    p: float = 1.0
    req: Request | None = None
    parent: "Job | None" = None
    t_start: float = -1.0
    t_done: float = -1.0
    state: str = "queued"          # queued, running, done, cancelled
    authoritative: bool = False
    dead: bool = False             # cancelled while running: finishes, result discarded
    next_req: Request | None = None


@dataclass(eq=False)
class Query:
    qid: int
    wearer: int
    ep: dict
    t_arr: float
    verified_upto: int = -1
    done: bool = False
    t_done: float = -1.0
    jobs: dict = field(default_factory=lambda: defaultdict(list))
    reqs: dict = field(default_factory=lambda: defaultdict(list))
    prev_tpl: dict = field(default_factory=dict)


class Pool:
    def __init__(self, name, m):
        self.name, self.m = name, m
        self.queue: list[Job] = []
        self.running: list[Job] = []
        self.busy_time = 0.0

    def backlog(self, now):
        """Expected wait for a new job: residual of running jobs plus queued work, over m servers."""
        resid = sum(max(0.0, j.t_start + j.service - now) for j in self.running)
        return (resid + sum(j.service for j in self.queue)) / self.m


class Sim:
    def __init__(self, test_eps, predictor, profiles, policy, n_wearers, rate, horizon, seed,
                 m_gpu=1, m_cpu=2, edge_scale=1.0, cloud_servers=0, pred_latency=0.002,
                 wifi_bw=50e6, wifi_rtt=0.005, downlink=0.015, window_prior=None, deadline=None,
                 tasks=("object", "gomoku", "go", "navigation"), rate_mult=None, dump=False):
        self.rng = random.Random(seed)
        self.nrng = np.random.default_rng(seed)
        self.eps_by_task = defaultdict(list)
        for e in test_eps:
            self.eps_by_task[e["task"]].append(e)
        self.tasks = [t for t in tasks if self.eps_by_task[t]]
        self.pred, self.prof, self.policy = predictor, profiles, policy
        self.n, self.rate, self.horizon = n_wearers, rate, horizon
        self.pools = {"gpu": Pool("gpu", m_gpu), "cpu": Pool("cpu", m_cpu)}
        self.scale = edge_scale
        self.cloud_servers = cloud_servers
        self.cloud_queue, self.cloud_busy = [], 0
        self.pred_latency = pred_latency
        self.wifi_bw, self.wifi_rtt, self.downlink = wifi_bw, wifi_rtt, downlink
        self.window_prior = window_prior or {}
        self.deadline = deadline or {}
        self.ev, self.seq, self.now = [], itertools.count(), 0.0
        self.jid = itertools.count()
        self.queries: list[Query] = []
        self.stats = defaultdict(float)
        self.auth_rate = defaultdict(float)  # EWMA arrival rate of authoritative jobs per pool
        self.last_auth = {}
        self.rate_mult = rate_mult or {}
        self.dump = dump
        self.cloud_busy_time = 0.0
        policy.bind(self)

    # ---------------- event plumbing ----------------
    def at(self, t, kind, *payload):
        heapq.heappush(self.ev, (t, next(self.seq), kind, payload))

    def run(self):
        for w in range(self.n):
            task = self.tasks[w % len(self.tasks)]
            self.at(self.rng.expovariate(self.rate * self.rate_mult.get(task, 1.0)), "arrive", w)
        while self.ev:
            t, _, kind, payload = heapq.heappop(self.ev)
            self.now = t
            getattr(self, "_" + kind)(*payload)
        return self

    # ---------------- arrivals and cloud ----------------
    def _arrive(self, w):
        if self.now > self.horizon:
            return
        task = self.tasks[w % len(self.tasks)]
        ep = self.rng.choice(self.eps_by_task[task])
        q = Query(len(self.queries), w, ep, self.now)
        q.prev_tpl[0] = "<start>"
        self.queries.append(q)
        up = self.wifi_rtt / 2 + ep.get("image_bytes", 60000) * 8 / self.wifi_bw
        self.send(q, 0, self.now + up, None)
        self.at(self.now + self.rng.expovariate(self.rate * self.rate_mult.get(task, 1.0)), "arrive", w)

    def tokens(self, q, k):
        if k >= len(q.ep["turns"]):
            return 0.0
        u = q.ep["turns"][k].get("usage") or {}
        return float(u.get("total_tokens") or (u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)))

    def window(self, q, k):
        """Expected response time of cloud turn k (offline prior per task and turn index)."""
        return self.window_prior.get((q.ep["task"], k), 3.0)

    def send(self, q, k, t, spec_from):
        if k >= len(q.ep["turns"]):
            return None
        req = Request(q, k, t, spec_from)
        q.reqs[k].append(req)
        self.stats["cloud_calls"] += 1
        self.stats["cloud_tokens"] += self.tokens(q, k)
        if spec_from is not None:
            self.stats["twohop_issued"] += 1
        if self.cloud_servers:
            self.at(t, "cloud_enqueue", req)
        else:
            self.at(t + q.ep["turns"][k]["latency"], "cloud_ret", req)
        self.at(t + self.pred_latency, "predict", req)
        return req

    def _cloud_enqueue(self, req):
        if self.cloud_busy < self.cloud_servers:
            self.cloud_busy += 1
            self.cloud_busy_time += req.q.ep["turns"][req.k]["latency"]
            self.at(self.now + req.q.ep["turns"][req.k]["latency"], "cloud_free", req)
        else:
            self.cloud_queue.append(req)

    def _cloud_free(self, req):
        self.cloud_busy -= 1
        while self.cloud_queue:
            nxt = self.cloud_queue.pop(0)
            if not nxt.valid and nxt.spec_from is not None:
                continue  # an invalidated pre-issued turn is dropped before it is served
            self.cloud_busy += 1
            self.cloud_busy_time += nxt.q.ep["turns"][nxt.k]["latency"]
            self.at(self.now + nxt.q.ep["turns"][nxt.k]["latency"], "cloud_free", nxt)
            break
        self._cloud_ret(req)

    def invalidate(self, req):
        if req is None or not req.valid:
            return
        req.valid = False
        if req.spec_from is not None:
            self.stats["twohop_wasted"] += 1
            self.stats["twohop_wasted_tokens"] += self.tokens(req.q, req.k)
        for j in list(req.q.jobs[req.k]):
            if j.req is req and not j.authoritative:
                self.cancel(j)

    # ---------------- prediction and speculative launch ----------------
    def _predict(self, req):
        q, k = req.q, req.k
        if q.done or not req.valid or q.verified_upto >= k:
            return
        prev = q.prev_tpl.get(k)
        if prev is None:
            return
        cands = [c for c in self.pred.predict(q.ep, prev) if not c[0].startswith("answer")]
        existing = {j.sig for j in q.jobs[k] if j.state != "cancelled" and not j.dead}
        cands = [c for c in cands if c[0] not in existing]
        for sig, p, _tpl in self.policy.select(q, k, cands):
            self.launch(q, k, sig, p, parent=req.spec_from, req=req)

    def service_of(self, q, k, sig):
        turns = q.ep["turns"]
        if k < len(turns) and turns[k].get("sig") == sig and "tool_service" in turns[k]:
            s = turns[k]["tool_service"]
        else:
            arr = self.prof.get(TOOL_OF(sig))
            s = float(self.nrng.choice(arr)) if arr is not None and len(arr) else 0.05
        return s * self.scale

    def launch(self, q, k, sig, p, parent=None, req=None):
        pool = POOL_OF.get(TOOL_OF(sig))
        if pool is None:
            return None
        j = Job(next(self.jid), q, k, sig, pool, self.service_of(q, k, sig), self.policy.spec_prio,
                True, self.now, p=p, req=req, parent=parent)
        q.jobs[k].append(j)
        self.stats["spec_launched"] += 1
        self.enqueue(j)
        return j

    def sort_queue(self, pool):
        sjf = self.policy.sjf_spec
        pool.queue.sort(key=lambda x: (x.prio, x.service if (sjf and x.prio > 0) else x.t_enq))

    def enqueue(self, j):
        pool = self.pools[j.pool]
        pool.queue.append(j)
        self.sort_queue(pool)
        self.try_start(pool)

    def try_start(self, pool):
        while len(pool.running) < pool.m and pool.queue:
            j = pool.queue.pop(0)
            if j.spec and not j.authoritative and self.policy.drop_stale(j):
                j.state = "cancelled"
                self.stats["spec_dropped"] += 1
                continue
            j.state, j.t_start = "running", self.now
            pool.running.append(j)
            self.at(self.now + j.service, "job_done", j)

    def _job_done(self, j):
        pool = self.pools[j.pool]
        pool.running.remove(j)
        pool.busy_time += j.service
        j.t_done = self.now
        q = j.q
        if j.dead:
            j.state = "cancelled"
            self.stats[f"wasted_{j.pool}"] += j.service
        else:
            j.state = "done"
            if j.authoritative:
                self.tool_ready(q, j.k, j)
            elif not q.done and q.verified_upto < j.k:
                self.policy.on_spec_done(q, j)
        self.try_start(pool)

    # ---------------- verification ----------------
    def _cloud_ret(self, req):
        req.returned, req.t_ret = True, self.now
        q = req.q
        if q.done or not req.valid:
            return
        if req.spec_from is not None and not req.confirmed:
            return  # pre-issued turn: wait for the previous turn's verification
        self.verified(q, req.k, req)

    def verified(self, q, k, req):
        turn = q.ep["turns"][k]
        q.verified_upto = k
        self.policy.on_verify(q, k, turn.get("sig", "answer"))
        self.stats["verifications"] += 1
        for other in list(q.reqs[k]):
            if other is not req:
                self.invalidate(other)
        if turn["action"] == "answer":
            self.cancel_all(q)
            q.done, q.t_done = True, self.now + self.downlink
            return
        sig = turn["sig"]
        hit = next((j for j in q.jobs[k] if j.sig == sig and j.state != "cancelled" and not j.dead), None)
        for j in list(q.jobs[k]):
            if j is not hit:
                self.cancel(j)
        q.prev_tpl[k + 1] = template(sig, q.ep)
        self.note_auth(POOL_OF.get(TOOL_OF(sig), "cpu"))
        self.stats["tool_turns"] += 1
        if hit is not None:
            self.stats["spec_hits"] += 1
            hit.authoritative = True
            if hit.state == "queued":
                hit.prio = 0
                self.sort_queue(self.pools[hit.pool])
            elif hit.state == "done":
                self.tool_ready(q, k, hit)
        else:
            j = Job(next(self.jid), q, k, sig, POOL_OF.get(TOOL_OF(sig), "cpu"),
                    self.service_of(q, k, sig), 0, False, self.now)
            j.authoritative = True
            q.jobs[k].append(j)
            self.enqueue(j)

    def tool_ready(self, q, k, job):
        if q.done:
            return
        mine = [r for r in q.reqs[k + 1] if r.valid and r.spec_from is job]
        for other in list(q.reqs[k + 1]):
            if other not in mine:
                self.invalidate(other)
        if mine:
            r = mine[0]
            r.confirmed = True
            self.stats["twohop_used"] += 1
            if r.returned:
                self.verified(q, k + 1, r)
            return
        self.send(q, k + 1, self.now, None)

    def cancel(self, j):
        if j.state == "queued":
            self.pools[j.pool].queue.remove(j)
            j.state = "cancelled"
            self.stats["spec_cancel_queued"] += 1
        elif j.state == "running":
            j.dead = True
            self.stats["spec_cancel_running"] += 1
        elif j.state == "done" and j.spec and not j.authoritative:
            self.stats[f"wasted_{j.pool}"] += j.service
            j.state = "cancelled"
        self.invalidate(j.next_req)
        for child in list(j.q.jobs.get(j.k + 1, [])):
            if child.parent is j and not child.authoritative:
                self.cancel(child)

    def cancel_all(self, q):
        for jobs in list(q.jobs.values()):
            for j in list(jobs):
                if j.state in ("queued", "running", "done") and not j.authoritative:
                    self.cancel(j)

    def note_auth(self, pool):
        last = self.last_auth.get(pool)
        if last is not None:
            gap = max(1e-3, self.now - last)
            self.auth_rate[pool] = 0.9 * self.auth_rate[pool] + 0.1 * (1.0 / gap)
        self.last_auth[pool] = self.now

    # ---------------- results ----------------
    def summary(self):
        done = [q for q in self.queries if q.done and q.t_arr > 0.1 * self.horizon]
        lat = np.array([q.t_done - q.t_arr for q in done])
        by_task = defaultdict(list)
        for q in done:
            by_task[q.ep["task"]].append(q.t_done - q.t_arr)
        out = {"n_done": len(done), "lat_mean": float(lat.mean()) if len(lat) else math.nan,
               "lat_p50": float(np.percentile(lat, 50)) if len(lat) else math.nan,
               "lat_p95": float(np.percentile(lat, 95)) if len(lat) else math.nan}
        for t, v in by_task.items():
            out[f"lat_mean_{t}"] = float(np.mean(v))
            out[f"lat_p95_{t}"] = float(np.percentile(v, 95))
            if t in self.deadline:
                out[f"deadline_hit_{t}"] = float(np.mean(np.array(v) <= self.deadline[t]))
        T = max(1e-9, self.now)
        for p in ("gpu", "cpu"):
            out[f"wasted_{p}_per_min"] = 60 * self.stats.get(f"wasted_{p}", 0.0) / T
            out[f"util_{p}"] = self.pools[p].busy_time / (T * self.pools[p].m)
        for k, v in self.stats.items():
            if not k.startswith("wasted_"):
                out[k] = v
        out["spec_hit_rate"] = self.stats["spec_hits"] / max(1, self.stats["tool_turns"])
        nq = max(1, len(self.queries))
        out["wasted_tokens_per_query"] = self.stats["twohop_wasted_tokens"] / nq
        out["cloud_calls_per_query"] = self.stats["cloud_calls"] / nq
        if self.cloud_servers:
            out["util_cloud"] = self.cloud_busy_time / (T * self.cloud_servers)
        if self.dump:
            out["per_query"] = [(q.ep["task"], round(q.t_done - q.t_arr, 4)) for q in done]
        return out
