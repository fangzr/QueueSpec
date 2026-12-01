"""Admission policies: QueueSpec and 2023-2026 baselines expressed in one shared-edge runtime.

Each baseline keeps the decision rule of its paper and inherits the same predictor, verification
and cancellation semantics, so the comparison isolates what to launch, when, and at what priority.
"""
from __future__ import annotations

import numpy as np

from .traces import TOOL_OF, template


class Policy:
    name = "base"
    spec_prio = 0       # 0 = same queue priority as authoritative jobs, 1 = below them
    sjf_spec = False    # shortest-job-first among speculative jobs
    twohop = False

    def bind(self, sim):
        self.sim = sim

    def select(self, q, k, cands):
        return []

    def on_spec_done(self, q, j):
        pass

    def drop_stale(self, j):
        return False

    def on_verify(self, q, k, true_sig):
        pass

    # helpers
    def mean_service(self, sig):
        arr = self.sim.prof.get(TOOL_OF(sig))
        return float(np.mean(arr)) * self.sim.scale if arr is not None and len(arr) else 0.05

    def elapsed_window(self, q, k):
        req = next((r for r in q.reqs[k] if r.valid), None)
        if req is None:
            return 0.0
        return max(0.0, self.sim.window(q, k) - (self.sim.now - req.t_send))

    def pre_issue(self, q, j):
        """Send turn k+1 now, assuming j's signature will be confirmed."""
        sim = self.sim
        if j.next_req is not None or q.verified_upto >= j.k:
            return
        if j.k + 1 >= len(q.ep["turns"]) or any(r.valid for r in q.reqs[j.k + 1]):
            return  # at most one outstanding pre-issued turn per session
        q.prev_tpl[j.k + 1] = template(j.sig, q.ep)
        j.next_req = sim.send(q, j.k + 1, sim.now, j)


class CloudOnly(Policy):
    name = "Cloud-only"


class SpecActions(Policy):
    """Speculative Actions (Ye et al., ICLR 2026): launch the top-k predicted actions, queue-blind."""

    def __init__(self, k=1):
        self.k = k
        self.name = f"SpecActions-top{k}"

    def select(self, q, k, cands):
        return cands[: self.k]


class ISP(Policy):
    """Interactive Speculative Planning (Hua et al., ICLR 2025): every approximation step runs
    speculatively and the next step is drafted without waiting for the target, with no resource model."""
    name = "ISP"
    twohop = True

    def select(self, q, k, cands):
        return cands[:1]

    def on_spec_done(self, q, j):
        self.pre_issue(q, j)


class DSP(Policy):
    """Dynamic Speculative Agent Planning (Guan et al., ICLR 2026): a per-state speculation depth
    learned offline from traces (0, 1 = tool, 2 = tool + next turn), trading latency for cost; queue-blind."""
    name = "DSP"
    twohop = True

    def __init__(self, depth_table):
        self.depth = depth_table

    def select(self, q, k, cands):
        return cands[:1] if self.depth.get((q.ep["task"], k), 0) >= 1 else []

    def on_spec_done(self, q, j):
        if self.depth.get((q.ep["task"], j.k), 0) >= 2:
            self.pre_issue(q, j)


class PASTE(Policy):
    """PASTE (Sui et al., 2026): pattern-mined calls admitted when confident, beneficial and within a
    speculative budget; speculative jobs run at low priority behind authoritative ones."""
    name = "PASTE"
    spec_prio = 1

    def __init__(self, conf=0.35, budget=2):
        self.conf, self.budget = conf, budget

    def select(self, q, k, cands):
        sim = self.sim
        out = []
        for c in sorted(cands, key=lambda c: -c[1]):
            if c[1] < self.conf:
                continue
            pool = sim.pools[_pool(c[0])]
            outstanding = sum(1 for j in pool.queue + pool.running if j.spec and not j.authoritative)
            if outstanding >= self.budget:
                continue
            gain = c[1] * min(self.mean_service(c[0]), self.elapsed_window(q, k))
            if gain > 0:
                out.append(c)
        return out


class SPAgent(Policy):
    """SPAgent (Huang et al., 2025): admit speculative samples greedily while the profiled latency gain at
    the current load stays positive; speculative jobs are served shortest-first and dropped when stale."""
    name = "SPAgent"
    spec_prio = 1
    sjf_spec = True

    def __init__(self, k=3, eps=0.01, stale=0.5):
        self.k, self.eps, self.stale = k, eps, stale

    def select(self, q, k, cands):
        sim = self.sim
        out, extra = [], {"gpu": 0.0, "cpu": 0.0}
        win = self.elapsed_window(q, k)
        for c in cands[: self.k]:
            pool = _pool(c[0])
            b = sim.pools[pool].backlog(sim.now) + extra[pool] / sim.pools[pool].m
            s = self.mean_service(c[0])
            gain = c[1] * min(s, max(0.0, win - b))
            if gain <= self.eps:
                break
            out.append(c)
            extra[pool] += s
        return out

    def drop_stale(self, j):
        return (self.sim.now - j.t_enq) > self.stale * self.sim.window(j.q, j.k)


class SMC(Policy):
    """Speculative Macro Commit (Liu et al., MLSP 2026): pre-execute a reliable multi-step tool macro.
    For verify-before-display we force a cloud check of every step instead of committing later steps."""
    name = "SMC"

    def __init__(self, tau=0.6):
        self.tau = tau

    def select(self, q, k, cands):
        return [c for c in cands[:1] if c[1] >= self.tau]

    def on_spec_done(self, q, j):
        sim = self.sim
        nxt = [c for c in sim.pred.predict(q.ep, template(j.sig, q.ep)) if not c[0].startswith("answer")]
        if nxt and nxt[0][1] >= self.tau and j.k + 1 < len(q.ep["turns"]):
            if not any(x.sig == nxt[0][0] and x.parent is j for x in q.jobs[j.k + 1]):
                sim.launch(q, j.k + 1, nxt[0][0], nxt[0][1], parent=j)


class QueueSpec(Policy):
    """QueueSpec: admit a branch only if its expected hidden latency exceeds its wrong-branch work and the
    waiting time it imposes on other wearers' authoritative jobs; optionally pre-issue the next turn."""
    spec_prio = 1

    def __init__(self, twohop=False, kw=0.05, kq=0.2, kc=0.5, theta0=0.05, de=0.10, kmax=3, tokens=None,
                 calib=True, beta=4.0):
        self.twohop = twohop
        self.name = "QueueSpec" + ("+2hop" if twohop else "")
        self.kw, self.kq, self.kc, self.theta0, self.de, self.kmax = kw, kq, kc, theta0, de, kmax
        self.tokens = tokens or {}
        self.calib, self.beta = calib, beta
        self.hits, self.trials = {}, {}     # online calibration per (task, previous call, rank)
        self.seen = {}                      # candidates considered per (query, turn)

    def calibrated(self, key, p_prior):
        """Beta-smoothed confirmation rate of this candidate rank in this state, shrunk to the prior."""
        if not self.calib:
            return p_prior
        n, h = self.trials.get(key, 0.0), self.hits.get(key, 0.0)
        return (h + self.beta * p_prior) / (n + self.beta)

    def on_verify(self, q, k, true_sig):
        for key, sig in self.seen.pop((q.qid, k), []):
            self.trials[key] = self.trials.get(key, 0.0) + 1.0
            self.hits[key] = self.hits.get(key, 0.0) + float(sig == true_sig)

    def externality(self, pool_name, s):
        sim = self.sim
        lam = sim.auth_rate[pool_name]
        pool = sim.pools[pool_name]
        rho = min(0.95, pool.busy_time / max(1e-9, sim.now * pool.m)) if sim.now > 0 else 0.0
        return lam * s * s / (2.0 * (1.0 - rho))

    def select(self, q, k, cands):
        sim = self.sim
        out, extra = [], {"gpu": 0.0, "cpu": 0.0}
        win = self.elapsed_window(q, k)
        prev = q.prev_tpl.get(k, "<start>")
        seen = self.seen.setdefault((q.qid, k), [])
        cal = []
        for r, c in enumerate(cands[: self.kmax]):
            key = (q.ep["task"], prev, r)
            seen.append((key, c[0]))
            cal.append((c[0], self.calibrated(key, c[1]), c[2]))
        cal.sort(key=lambda c: -c[1])
        for c in cal:
            sig, p = c[0], c[1]
            pool = _pool(sig)
            P = sim.pools[pool]
            b = P.backlog(sim.now) + extra[pool] / P.m
            floor = self.theta0 + self.de * min(3, len(P.queue))
            if p < floor:
                continue
            s = self.mean_service(sig)
            hidden = min(s, max(0.0, win - b))
            if self.twohop:
                hidden += max(0.0, win - b - s)
            wrong = s if b < win else 0.0
            u = p * hidden - (1 - p) * (self.kw * wrong + self.kq * self.externality(pool, s))
            if u > 0:
                out.append(c)
                extra[pool] += s
        return out

    def cloud_externality(self, q, k):
        """Marginal waiting that one wrong pre-issued turn imposes on all other turns at an FCFS cloud queue,
        Lambda E[S^2] / (2 (1 - rho)^2) per replica, i.e. Eq. (marginal-congestion) of the analysis."""
        sim = self.sim
        if not sim.cloud_servers or sim.now <= 0:
            return 0.0
        L = sim.window(q, k)
        rho = min(0.97, sim.cloud_busy_time / (sim.now * sim.cloud_servers))
        lam = sim.stats["cloud_calls"] / sim.now / sim.cloud_servers
        return lam * 1.2 * L * L / (2.0 * (1.0 - rho) ** 2)

    def on_spec_done(self, q, j):
        if not self.twohop:
            return
        alive = [x.p for x in q.jobs[j.k] if x.spec and x.state != "cancelled" and not x.dead and x is not j]
        if alive and j.p < max(alive):
            return  # only the most confident live branch may pre-issue the next turn
        rem = self.elapsed_window(q, j.k)
        tok = self.tokens.get((q.ep["task"], j.k + 1), 2000.0)
        u2 = j.p * rem - (1 - j.p) * (self.kc * tok / 1000.0 + self.kq * self.cloud_externality(q, j.k + 1))
        if u2 > 0:
            self.pre_issue(q, j)


def _pool(sig):
    from .simulator import POOL_OF
    return POOL_OF.get(TOOL_OF(sig), "cpu")
