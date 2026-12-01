"""Live QueueSpec runtime on the Jetson edge.

The controller subclasses the trace-driven simulator, so the live system runs exactly the admission,
verification, promotion and cancellation code of the evaluation. Three things change:
  * cloud turns are real chat-completion requests. The transcript stores every tool call in canonical form,
    so a pre-issued turn is byte-identical to the request cloud-only execution would send after verification;
  * edge jobs run for real: GPU tools (YOLO11s, Depth-Anything-V2, KataGo) on one GPU worker thread and
    CPU tools (board reader, Gomoku engine, planner) on two worker processes;
  * time is the wall clock, and events come from completions instead of a simulated heap.

Queries arrive from the built-in replayer (emulated wearers) or over HTTP (glasses).

usage (from the code directory, see run_live.sh):
  python -m runtime.live --policy QueueSpec+2hop --single go_048          # one query, print its timeline
  python -m runtime.live --policy QueueSpec+2hop --wearers 8 --duration 300 --out ../live/qs_n8.jsonl
  python -m runtime.live --policy QueueSpec+2hop --http 8765 --http-host 10.42.0.1 --out ../live/glass.jsonl
      # serve glasses on the hotspot until SIGTERM, then write all records. Add --wearers N to emulate others.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import random
import re
import signal
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.run_agent import SYSTEM_REACT, chat, fill_defaults, image_b64, parse_json, query_for, sig_of  # noqa: E402
from runtime import cpu_tools  # noqa: E402
from sim import run_experiments as RX  # noqa: E402
from sim.simulator import POOL_OF, Job, Query, Request, Sim  # noqa: E402
from sim.traces import TOOL_OF, PatternPredictor, load_episodes, split, template, tool_profiles  # noqa: E402
from tools.edge_tools import EdgeTools  # noqa: E402

TASKS = ("object", "gomoku", "go", "navigation")
# Image paths in index.json files written on another machine start with this prefix; it is replaced by --data.
SRC_PREFIX = os.environ.get("QS_SRC_PREFIX", "")


# ---------------------------------------------------------------- canonical transcript
def args_of_sig(sig: str) -> dict:
    """Arguments of a canonical signature, e.g. detect_objects(chair,person) -> {"classes": [...]}."""
    if "(" not in sig:
        return {}
    name, inner = sig.split("(", 1)
    inner = inner[:-1]
    if name == "detect_objects":
        return {"classes": [c for c in inner.split(",") if c]}
    if name == "read_board":
        return {"game": inner}
    if name in ("gomoku_best_move", "go_analyze"):
        return {"to_play": inner}
    return {}


def canon_call(sig: str) -> str:
    return json.dumps({"action": TOOL_OF(sig), "args": args_of_sig(sig)})


def follow_up(messages, sig, result):
    """Transcript of the next turn after tool call `sig` returned `result`."""
    return messages + [{"role": "assistant", "content": canon_call(sig)},
                       {"role": "user", "content": "Tool result: " + json.dumps(result)}]


def digest(messages) -> str:
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- GPU worker
def clear_katago_cache(kg):
    with kg.lock:
        kg.proc.stdin.write(json.dumps({"id": "clear_cache", "action": "clear_cache"}) + "\n")
        kg.proc.stdin.flush()
        while True:
            line = kg.proc.stdout.readline()
            if not line:
                raise RuntimeError("katago exited")
            if json.loads(line).get("id") == "clear_cache":
                return


class GpuTools:
    """One GPU worker thread running detection, depth estimation and KataGo."""

    def __init__(self, katago, yolo, cold_katago=True):
        self.t = EdgeTools(device="cuda:0", katago=katago, yolo=yolo)
        self.cold = cold_katago
        self.ex = ThreadPoolExecutor(1, thread_name_prefix="gpu")

    def run(self, action, image, args, state, to_play):
        sess = cpu_tools.Session(image, to_play)
        cpu_tools.apply_state(sess, state)
        fn = getattr(self.t, "_" + action, None)
        if action == "go_analyze" and self.cold and self.t.katago is not None:
            clear_katago_cache(self.t.katago)  # replayed boards repeat; each wearer's board is new in practice
        t0 = time.perf_counter()
        try:
            res = fn(sess, args) if fn is not None else {"error": f"unknown tool {action}"}
        except Exception as e:  # noqa: BLE001
            res = {"error": f"{type(e).__name__}: {e}"}
        self.t._sync()
        return res, time.perf_counter() - t0, cpu_tools.updates(sess, state)


# ---------------------------------------------------------------- controller
class LiveEdge(Sim):
    def __init__(self, policy, ctx, model, gpu, cpu_ex, log_path, max_turns=5, max_tokens=1024):
        super().__init__([], ctx["pred"], ctx["prof"], policy, 0, 0.0, math.inf, 0, m_gpu=1, m_cpu=2,
                         edge_scale=1.0, window_prior=ctx["window"])
        self.ctx, self.model, self.gpu, self.cpu_ex = ctx, model, gpu, cpu_ex
        self.max_turns, self.max_tokens = max_turns, max_tokens
        self.events: queue.Queue = queue.Queue()
        self.cloud_ex = ThreadPoolExecutor(64, thread_name_prefix="cloud")
        self.log = open(log_path, "a") if log_path else None
        self.t0 = time.monotonic()
        self.inflight = 0
        self.thread = threading.Thread(target=self.loop, daemon=True)

    # ---- event plumbing
    def clock(self):
        return time.monotonic() - self.t0

    def post(self, kind, *payload):
        self.events.put((kind, payload))

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.post("stop")
        self.thread.join(timeout=10)

    def loop(self):
        while True:
            kind, payload = self.events.get()
            if kind == "stop":
                return
            self.now = self.clock()
            try:
                getattr(self, "_" + kind)(*payload)
            except Exception:  # noqa: BLE001
                traceback.print_exc()

    def at(self, t, kind, *payload):  # the simulator's heap is not used live
        raise RuntimeError(f"unexpected scheduled event {kind}")

    # ---- priors used by the policies
    def service_of(self, q, k, sig):
        arr = self.prof.get(TOOL_OF(sig))
        return float(np.mean(arr)) if arr is not None and len(arr) else 0.05

    def tokens(self, q, k):
        return float(self.ctx["tokens"].get((q.ep["task"], k), 0.0))

    # ---- arrivals
    def submit(self, rec, wearer=0):
        """Thread-safe: enqueue one query; returns (event, result box)."""
        b64, nbytes = image_b64(rec["image"])
        ev, box = threading.Event(), {}
        self.post("arrive_live", rec, wearer, b64, nbytes, ev, box, self.clock())
        return ev, box

    def _arrive_live(self, rec, wearer, b64, nbytes, ev, box, t_sub):
        ep = {"id": rec["id"], "task": rec["task"], "query": rec["question"], "turns": [None] * self.max_turns}
        q = Query(len(self.queries), wearer, ep, t_sub)
        q.rec, q.ev, q.box, q.to_play, q.nbytes = rec, ev, box, rec.get("to_play"), nbytes
        q.base = [{"role": "system", "content": SYSTEM_REACT},
                  {"role": "user", "content": [{"type": "text", "text": "Question: " + rec["question"]},
                                               {"type": "image_url",
                                                "image_url": {"url": "data:image/jpeg;base64," + b64}}]}]
        q.committed, q.error = [], None
        q.prev_tpl[0] = "<start>"
        self.queries.append(q)
        self.send(q, 0, self.now, None)

    # ---- cloud
    def send(self, q, k, t, spec_from, from_job=None, retry_msgs=None):
        if k >= self.max_turns:
            return None
        req = Request(q, k, self.now, spec_from)
        if k == 0:
            msgs = list(q.base)
        elif retry_msgs is not None:
            msgs = retry_msgs
        else:
            src = spec_from if spec_from is not None else from_job
            msgs = follow_up(src.req.messages, src.sig, src.result)
        req.messages, req.digest = msgs, digest(msgs)
        req.tokens, req.action, req.sig, req.error = None, None, None, None
        q.reqs[k].append(req)
        self.stats["cloud_calls"] += 1
        if spec_from is not None:
            self.stats["twohop_issued"] += 1
        self.inflight += 1
        self.cloud_ex.submit(self._cloud_call, req)
        self.post("predict", req)
        return req

    def _cloud_call(self, req):
        try:
            content, usage, lat, _ = chat(self.model, req.messages, self.max_tokens, {})
            self.post("cloud_ret_live", req, content, usage, lat, None)
        except Exception as e:  # noqa: BLE001
            self.post("cloud_ret_live", req, "", {}, 0.0, f"{type(e).__name__}: {e}"[:300])

    def _cloud_ret_live(self, req, content, usage, lat, err):
        self.inflight -= 1
        q = req.q
        req.content, req.usage, req.api_latency, req.error = content, usage, lat, err
        req.tokens = float((usage or {}).get("total_tokens") or 0.0)
        self.stats["cloud_tokens"] += req.tokens
        if err:
            req.returned, req.t_ret = True, self.now
            if q.done:
                return
            if req.spec_from is not None and not req.confirmed:
                self.invalidate(req)  # the authoritative path resends when the tool is verified
                return
            if req.valid:
                q.error = err
                self.finish(q, None)
            return
        obj = parse_json(content)
        if obj is None and content.strip():
            obj = {"action": "answer", "args": {"text": content.strip()}}
        if obj is None:
            req.action, req.sig, req.args = "parse_error", "parse_error", {}
        else:
            action = str(obj.get("action", "")).strip()
            args = fill_defaults(action, obj.get("args"), SimpleNamespace(to_play=q.to_play))
            req.action, req.args, req.sig = action, args, sig_of(action, args)
            req.text = str(args.get("text", ""))[:400] if action == "answer" else None
        self._cloud_ret(req)

    # ---- verification
    def verified(self, q, k, req):
        q.verified_upto = k
        self.policy.on_verify(q, k, req.sig)
        self.stats["verifications"] += 1
        for other in list(q.reqs[k]):
            if other is not req:
                self.invalidate(other)
        q.committed.append(req)
        if req.action == "answer":
            self.finish(q, req.text)
            return
        if req.action == "parse_error":
            for j in list(q.jobs[k]):
                self.cancel(j)
            if k + 1 >= self.max_turns:
                self.finish(q, None)
                return
            q.prev_tpl[k + 1] = q.prev_tpl.get(k, "<start>")
            retry = req.messages + [{"role": "assistant", "content": req.content or "(empty)"},
                                    {"role": "user", "content": "Reply with exactly one JSON object as specified."}]
            self.send(q, k + 1, self.now, None, retry_msgs=retry)
            return
        sig = req.sig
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
            j = Job(next(self.jid), q, k, sig, POOL_OF.get(TOOL_OF(sig), "cpu"), self.service_of(q, k, sig), 0,
                    False, self.now)
            j.authoritative, j.req = True, req
            q.jobs[k].append(j)
            self.enqueue(j)

    def tool_ready(self, q, k, job):
        if q.done:
            return
        if k + 1 >= self.max_turns:
            self.finish(q, None)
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
                if r.error:
                    self.send(q, k + 1, self.now, None, from_job=job)
                else:
                    self.verified(q, k + 1, r)
            return
        self.send(q, k + 1, self.now, None, from_job=job)

    # ---- edge jobs
    def state_for(self, j):
        lineage, p = [], j.parent
        while p is not None:
            lineage.append(p)
            p = p.parent
        ks = {x.k for x in lineage}
        committed = [x for kk in range(j.k) for x in j.q.jobs[kk]
                     if kk not in ks and x.authoritative and x.state == "done"]
        st = {}
        for x in sorted(committed + lineage, key=lambda x: x.k):
            st.update(getattr(x, "updates", None) or {})
        return st

    def try_start(self, pool):
        while len(pool.running) < pool.m and pool.queue:
            j = pool.queue.pop(0)
            if j.spec and not j.authoritative and self.policy.drop_stale(j):
                j.state = "cancelled"
                self.stats["spec_dropped"] += 1
                continue
            j.state, j.t_start = "running", self.now
            pool.running.append(j)
            self.dispatch(j)

    def dispatch(self, j):
        q, action, args = j.q, TOOL_OF(j.sig), args_of_sig(j.sig)
        state = self.state_for(j)
        if j.pool == "gpu":
            fut = self.gpu.ex.submit(self.gpu.run, action, q.rec["image"], args, state, q.to_play)
        else:
            fut = self.cpu_ex.submit(cpu_tools.run, action, q.rec["image"], args, state, q.to_play)
        fut.add_done_callback(lambda f, j=j: self.post("job_done_live", j, f))

    def _job_done_live(self, j, fut):
        try:
            res, dt, upd = fut.result()
        except Exception as e:  # noqa: BLE001
            res, dt, upd = {"error": f"{type(e).__name__}: {e}"}, 0.0, {}
        j.result, j.updates, j.service = res, upd, dt
        self._job_done(j)

    # ---- completion
    def equivalent(self, q):
        """Every committed turn was sent with exactly the transcript of the committed turns before it."""
        c = q.committed
        for i in range(1, len(c)):
            prev = c[i - 1]
            if prev.action == "parse_error":
                continue
            job = next((x for x in q.jobs[prev.k] if x.authoritative and x.state == "done" and x.sig == prev.sig), None)
            if job is None or digest(follow_up(prev.messages, prev.sig, job.result)) != c[i].digest:
                return False
        return bool(c) and c[0].digest == digest(q.base)

    def finish(self, q, text):
        if q.done:
            return
        self.cancel_all(q)
        q.done, q.t_done, q.answer = True, self.now, text
        q.equiv = self.equivalent(q) if not q.error else False
        q.box.update({"qid": q.qid, "answer": text, "latency": q.t_done - q.t_arr, "equivalent": q.equiv,
                      "turns": len(q.committed), "error": q.error})
        q.ev.set()

    def record(self, q):
        rq = []
        for k, lst in sorted(q.reqs.items()):
            for r in lst:
                rq.append({"k": k, "pre_issued": r.spec_from is not None, "t_send": r.t_send - q.t_arr,
                           "t_ret": (r.t_ret - q.t_arr) if r.returned else None, "valid": r.valid,
                           "confirmed": r.confirmed, "committed": r in q.committed, "tokens": r.tokens,
                           "api_latency": getattr(r, "api_latency", None), "sig": r.sig, "error": r.error})
        jb = []
        for k, lst in sorted(q.jobs.items()):
            for j in lst:
                jb.append({"k": k, "sig": j.sig, "spec": j.spec, "authoritative": j.authoritative, "state": j.state,
                           "dead": j.dead, "t_enq": j.t_enq - q.t_arr,
                           "t_start": (j.t_start - q.t_arr) if j.t_start >= 0 else None,
                           "t_done": (j.t_done - q.t_arr) if j.t_done >= 0 else None,
                           "service": j.service if j.t_done >= 0 else None})
        return {"qid": q.qid, "wearer": q.wearer, "task": q.ep["task"], "id": q.ep["id"], "t_arr": q.t_arr,
                "done": q.done, "latency": (q.t_done - q.t_arr) if q.done else None, "answer": q.answer if q.done else None,
                "equivalent": getattr(q, "equiv", None), "error": q.error, "image_bytes": q.nbytes,
                "requests": rq, "jobs": jb}


# ---------------------------------------------------------------- setup
def load_context(traces, model):
    eps = load_episodes(traces, model)
    if not eps:
        # Without traces the predictor and priors are empty and QueueSpec silently stops speculating.
        raise SystemExit(f"no traces for {model} in {traces}; pass --trace-model for a model served by another provider")
    train, test = split(eps)
    pred = PatternPredictor().fit(train)
    prof = tool_profiles(train)
    window, tokens, depth = RX.priors(train, pred, prof, 1.0)
    RX.CTX.update(dict(test=test, plan_test=[], pred=pred, prof=prof, window=window, tokens=tokens, depth=depth))
    return RX.CTX


def load_recs(data, test_ids):
    recs = {}
    for task in TASKS:
        for r in json.load(open(os.path.join(data, task, "index.json"))):
            if r["id"] in test_ids:
                r = dict(r, image=r["image"].replace(SRC_PREFIX, data) if SRC_PREFIX else r["image"])
                r["question"] = query_for(r)
                recs[r["id"]] = r
    return recs


def summarize(edge, warmup, duration):
    done = [q for q in edge.queries if q.done and not q.error and q.t_arr >= warmup]
    lat = np.array([q.t_done - q.t_arr for q in done]) if done else np.array([np.nan])
    T = max(1e-9, edge.now)
    out = {"policy": edge.policy.name, "model": edge.model, "n_queries": len(edge.queries), "n_done": len(done),
           "errors": sum(1 for q in edge.queries if q.error), "lat_mean": float(np.mean(lat)),
           "lat_p50": float(np.percentile(lat, 50)), "lat_p95": float(np.percentile(lat, 95)),
           "equivalent": float(np.mean([q.equiv for q in done])) if done else math.nan}
    for t in TASKS:
        v = [q.t_done - q.t_arr for q in done if q.ep["task"] == t]
        if v:
            out[f"lat_mean_{t}"], out[f"n_{t}"] = float(np.mean(v)), len(v)
    for p in ("gpu", "cpu"):
        out[f"util_{p}"] = edge.pools[p].busy_time / (T * edge.pools[p].m)
        out[f"wasted_{p}_per_min"] = 60 * edge.stats.get(f"wasted_{p}", 0.0) / T
    allq = edge.queries
    nq = max(1, len(allq))
    toks = [r.tokens or 0.0 for q in allq for lst in q.reqs.values() for r in lst]
    wasted = [r.tokens or 0.0 for q in allq for lst in q.reqs.values() for r in lst if r not in q.committed]
    out.update({"cloud_calls_per_query": edge.stats["cloud_calls"] / nq, "tokens_per_query": sum(toks) / nq,
                "wasted_tokens_per_query": sum(wasted) / nq,
                "pre_issued_per_query": edge.stats["twohop_issued"] / nq,
                "spec_hit_rate": edge.stats["spec_hits"] / max(1, edge.stats["tool_turns"]),
                "spec_launched_per_query": edge.stats["spec_launched"] / nq, "duration": duration})
    return out


def replay(edge, recs, wearers, rate, rate_mult, duration, seed, stop=None):
    """Emulated wearers: wearer w runs task w mod 4 and asks questions as a Poisson process."""
    by_task = {t: [r for r in recs.values() if r["task"] == t] for t in TASKS}
    active = [t for t in TASKS if by_task[t]]
    t_start = time.monotonic()
    stop = stop or threading.Event()

    def wearer(w):
        rng = random.Random(seed * 1000 + w)
        task = active[w % len(active)]
        lam = rate * rate_mult.get(task, 1.0)
        t = rng.expovariate(lam)
        while t < duration:
            delay = t_start + t - time.monotonic()
            if stop.wait(max(delay, 0)):
                return
            edge.submit(rng.choice(by_task[task]), w)
            t += rng.expovariate(lam)

    th = [threading.Thread(target=wearer, args=(w,), daemon=True) for w in range(wearers)]
    for x in th:
        x.start()
    for x in th:
        x.join()


MAX_BODY = 16 * 1024 * 1024  # a 1920-pixel JPEG in base64 is about 1 MB
GLASSES_WEARER = 1000        # emulated wearers use 0 to N-1


class BadQuery(ValueError):
    pass


def parse_query(raw):
    """Validate one glasses request. Frames arrive inline, so a client can never name a file on the edge."""
    try:
        body = json.loads(raw)
        task = body["task"]
        jpeg = base64.b64decode(body["image_b64"], validate=True)
        wearer = int(body.get("wearer", GLASSES_WEARER))
    except (KeyError, TypeError, ValueError) as e:
        raise BadQuery(f"malformed request: {e}")
    if task not in TASKS:
        raise BadQuery("unknown task")
    if jpeg[:3] != b"\xff\xd8\xff":
        raise BadQuery("image is not a JPEG")
    to_play, target, question = body.get("to_play"), body.get("target"), body.get("question")
    if task in ("go", "gomoku") and to_play not in ("black", "white"):
        raise BadQuery("to_play must be black or white")
    if task == "object" and not (isinstance(target, str) and re.fullmatch(r"[A-Za-z0-9 -]{1,40}", target)):
        raise BadQuery("target must be a short object name")
    if question is not None and not (isinstance(question, str) and 0 < len(question) <= 200):
        raise BadQuery("question must be 1 to 200 characters")
    return task, to_play, target, question, wearer, jpeg


def make_server(edge, host, port, data, info):
    frames = os.path.abspath(os.path.join(data, "..", "live_frames"))
    os.makedirs(frames, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        timeout = 60  # a stalled upload must not hold a thread forever

        def log_message(self, *a):
            pass

        def reply(self, code, obj):
            out = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ok": True, **info})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            t0 = time.monotonic()
            if self.path != "/query":
                self.reply(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                n = -1
            if not 0 < n <= MAX_BODY:
                self.close_connection = True
                self.reply(413, {"error": "body must be between 1 byte and 16 MB"})
                return
            raw = self.rfile.read(n)
            t_body = time.monotonic()
            if len(raw) < n:
                return
            try:
                task, to_play, target, question, wearer, jpeg = parse_query(raw)
            except BadQuery as e:
                self.reply(400, {"error": str(e)})
                return
            fd, path = tempfile.mkstemp(suffix=".jpg", dir=frames)
            with os.fdopen(fd, "wb") as f:
                f.write(jpeg)
            rec = {"id": os.path.basename(path), "task": task, "image": path, "to_play": to_play, "target": target}
            rec["question"] = question or query_for(rec)
            try:
                ev, box = edge.submit(rec, wearer)
            except Exception as e:
                os.unlink(path)
                self.reply(400, {"error": f"frame not readable: {type(e).__name__}"})
                return
            if not ev.wait(timeout=300):
                self.reply(504, {"error": "no answer within 300 s"})
                return
            self.reply(200, dict(box, frame=rec["id"], edge_upload_ms=(t_body - t0) * 1e3,
                                 edge_ms=(time.monotonic() - t_body) * 1e3))

    return ThreadingHTTPServer((host, port), H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tokenhub:glm-5.3-flash")
    ap.add_argument("--trace-model", default="",
                    help="model whose traces train the predictor, e.g. tokenhub:glm-5.3-flash when the same model "
                         "is called through openrouter:z-ai/glm-5.3-flash; defaults to --model")
    ap.add_argument("--traces", default="traces_jetson")
    ap.add_argument("--data", default=os.environ.get("QS_DATA", os.path.expanduser("~/queuespec/data")))
    ap.add_argument("--policy", default="QueueSpec+2hop")
    ap.add_argument("--katago", default="")
    ap.add_argument("--yolo", default="weights/yolo11s.pt")
    ap.add_argument("--warm-katago", action="store_true", help="keep the KataGo cache across queries")
    ap.add_argument("--single", default="", help="run one held-out episode id alone and print its timeline")
    ap.add_argument("--wearers", type=int, default=0)
    ap.add_argument("--rate", type=float, default=0.05)
    ap.add_argument("--rate-mult", default='{"navigation": 4.0}')
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--warmup", type=float, default=0.1, help="fraction of the run discarded as warm-up")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--http", type=int, default=0)
    ap.add_argument("--http-host", default="127.0.0.1", help="address to serve on, the hotspot 10.42.0.1 for glasses")
    ap.add_argument("--serve-for", type=float, default=0, help="stop an HTTP-only run after this many seconds")
    ap.add_argument("--out", default="")
    ap.add_argument("--real-index", default="", help="JSON list of real X3 Pro queries used instead of the held-out set")
    a = ap.parse_args()

    tag = (a.trace_model or a.model).replace(":", "_").replace("/", "_")
    ctx = load_context(a.traces, tag)
    recs = load_recs(a.data, {e["id"] for e in ctx["test"]})
    if a.real_index:
        recs = {r["id"]: dict(r, question=query_for(r)) for r in json.load(open(a.real_index))}
    cpu_ex = ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"))
    for f in [cpu_ex.submit(cpu_tools.warm) for _ in range(4)]:
        f.result()
    gpu = GpuTools(json.loads(a.katago) if a.katago else None, a.yolo, cold_katago=not a.warm_katago)
    edge = LiveEdge(RX.make_policy(a.policy), ctx, a.model, gpu, cpu_ex, None).start()
    print(f"ready: {a.policy}, {a.model}, {len(recs)} held-out queries", flush=True)

    if a.single:
        ev, box = edge.submit(recs[a.single])
        ev.wait(timeout=300)
        q = edge.queries[0]
        t_end = time.monotonic() + 60
        while edge.inflight and time.monotonic() < t_end:
            time.sleep(0.2)
        rec = edge.record(q)
        print(json.dumps(rec, indent=1, default=str))
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps({"policy": a.policy, **rec}) + "\n")
    elif a.wearers or a.http:
        stop = threading.Event()
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: stop.set())
        srv = None
        if a.http:
            srv = make_server(edge, a.http_host, a.http, a.data, {"policy": a.policy, "model": a.model})
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            print(f"serving glasses on {a.http_host}:{a.http}", flush=True)
        t_run = time.monotonic()
        if a.wearers:
            replay(edge, recs, a.wearers, a.rate, json.loads(a.rate_mult), a.duration, a.seed, stop)
        else:
            t_stop = t_run + a.serve_for if a.serve_for > 0 else math.inf
            while not stop.wait(1.0) and time.monotonic() < t_stop:
                pass
        T = time.monotonic() - t_run
        if a.wearers:
            T = min(T, a.duration)
        if srv:
            srv.shutdown()  # no new glasses queries while the ones in flight finish
        t_end = time.monotonic() + 240
        while (edge.inflight or not all(q.done for q in edge.queries)) and time.monotonic() < t_end:
            time.sleep(0.5)
        time.sleep(0.5)  # let HTTP handlers write their last responses
        edge.stop()
        if edge.queries:
            summ = summarize(edge, a.warmup * T if a.wearers else 0.0, T)
            summ.update({"wearers": a.wearers, "seed": a.seed, "rate": a.rate, "model": a.model,
                         "trace_model": a.trace_model or a.model})
            print(json.dumps(summ, indent=1))
            if a.out:
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                with open(a.out, "w") as f:
                    f.write(json.dumps({"summary": summ}) + "\n")
                    for q in edge.queries:
                        f.write(json.dumps(edge.record(q)) + "\n")
    cpu_ex.shutdown(cancel_futures=True)
    os._exit(0)


if __name__ == "__main__":
    main()
