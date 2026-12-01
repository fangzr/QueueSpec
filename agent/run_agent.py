"""Run a cloud VLM agent on AI-glasses episodes with real edge tools and log traces.

modes:
  react  one tool call per cloud turn (the authoritative agent QueueSpec accelerates)
  plan   LLMCompiler-style: the first turn plans every tool call, tools run, one final turn answers

usage:
  python run_agent.py --model tokenhub:glm-5.3-flash --tasks object,gomoku,go,navigation \
      --data data --out traces --limit 80 --workers 4
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.edge_tools import EdgeTools, Session, canonical  # noqa: E402

# API endpoints and keys come from a KEY=VALUE file outside the repository (see configs/api.env.example).
ENV_FILE = os.path.expanduser(os.environ.get("QS_ENV_FILE", "~/.config/queuespec/api.env"))
ENV = dict(l.strip().split("=", 1) for l in open(ENV_FILE) if "=" in l) if os.path.exists(ENV_FILE) else {}
ENV.update({k: v for k, v in os.environ.items() if k.endswith(("_API_KEY", "_BASE_URL"))})
BASES = {"tokenhub": (ENV.get("TOKENHUB_BASE_URL"), ENV.get("TOKENHUB_API_KEY")),
         "gemini": (ENV.get("GEMINI_OPENAI_BASE_URL"), ENV.get("GEMINI_API_KEY")),
         "openrouter": (ENV.get("OPENROUTER_BASE_URL"), ENV.get("OPENROUTER_API_KEY"))}

TOOLS_DOC = """Tools (one call per turn):
- detect_objects(classes): detect the listed COCO object classes in the frame; returns side (left/center/right), size and confidence.
- estimate_depth(): how close the nearest obstacle is in the left, center and right parts of the walking path.
- read_board(game): read the Gomoku or Go board in the frame; game is "gomoku" or "go".
- gomoku_best_move(to_play): best next Gomoku move for "black" or "white" on the last board read.
- go_analyze(to_play): candidate Go moves, win rate and score lead for "black" or "white" on the last board read.
- plan_path(): walking direction from the last depth and detection results.
- answer(text): the final reply to the user, at most 25 words. This ends the session."""

SYSTEM_REACT = ("You are the assistant on a user's AI glasses. You receive the frame the glasses captured and the "
                "user's question, and you may call edge tools.\n" + TOOLS_DOC +
                "\nReply with exactly one JSON object and nothing else: {\"action\": \"<tool>\", \"args\": {...}}. "
                "Call tools when they help; never invent board positions or detections.")
SYSTEM_PLAN = ("You are the assistant on a user's AI glasses. You receive the frame the glasses captured and the "
               "user's question.\n" + TOOLS_DOC +
               "\nFirst, plan ALL tool calls you will need, in execution order, in one reply: "
               "{\"plan\": [{\"action\": \"<tool>\", \"args\": {...}}, ...]}. Do not include answer in the plan. "
               "You will then receive every tool result and must reply {\"action\": \"answer\", \"args\": {\"text\": \"...\"}}.")


def query_for(rec):
    t = rec["task"]
    if t == "object":
        return f"Where is the {rec['target']}? Tell me which side and roughly how far."
    if t == "gomoku":
        return f"We are playing Gomoku and I play {rec['to_play']}. Where should I play next?"
    if t == "go":
        return f"I am playing Go as {rec['to_play']}. What is a good next move, and who is ahead?"
    return "I want to keep walking forward. Is the way ahead clear, and which way should I go?"


def image_b64(path, max_side=768):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode(), len(buf)


def chat(spec, messages, max_tokens, extra):
    prov, model = spec.split(":", 1)
    base, key = BASES[prov]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    body.update(extra)
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for attempt in range(4):
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(req, timeout=180))
            lat = time.time() - t0
            msg = r["choices"][0]["message"]
            return (msg.get("content") or ""), r.get("usage", {}), lat, t0
        except urllib.error.HTTPError as e:
            err = e.read()[:200]
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {err!r}")
        except Exception:  # noqa: BLE001
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def fill_defaults(action, args, sess):
    if isinstance(args, dict):
        args = dict(args)
    elif isinstance(args, (list, tuple)):
        args = {"classes": list(args)} if action == "detect_objects" else {}
    elif isinstance(args, str) and action == "read_board":
        args = {"game": args}
    elif isinstance(args, str) and action == "answer":
        args = {"text": args}
    else:
        args = {}
    if action in ("gomoku_best_move", "go_analyze"):
        args["to_play"] = str(args.get("to_play") or sess.to_play or "black").lower()
    return args


def sig_of(action, args):
    s = canonical(action, args)
    if action in ("gomoku_best_move", "go_analyze"):
        s = f"{action}({args.get('to_play')})"
    return s


def run_react(spec, rec, tools, max_tokens, extra, max_turns=5):
    sess = Session(rec["image"], rec.get("to_play"))
    b64, nbytes = image_b64(rec["image"])
    msgs = [{"role": "system", "content": SYSTEM_REACT},
            {"role": "user", "content": [{"type": "text", "text": "Question: " + query_for(rec)},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}]
    turns, t_start, answer = [], time.time(), None
    for k in range(max_turns):
        content, usage, lat, t0 = chat(spec, msgs, max_tokens, extra)
        obj = parse_json(content)
        if obj is None and content.strip():
            # A plain-text reply is the model's final answer to the wearer.
            obj = {"action": "answer", "args": {"text": content.strip()}, "plain_text": True}
        if obj is None:
            msgs += [{"role": "assistant", "content": content or "(empty)"},
                     {"role": "user", "content": "Reply with exactly one JSON object as specified."}]
            turns.append({"k": k, "latency": lat, "t_send": t0 - t_start, "usage": usage, "action": "parse_error",
                          "raw": (content or "")[:300]})
            continue
        action = str(obj.get("action", "")).strip()
        args = fill_defaults(action, obj.get("args"), sess)
        turn = {"k": k, "latency": lat, "t_send": t0 - t_start, "usage": usage, "action": action, "args": args,
                "sig": sig_of(action, args), "raw": content[:300]}
        if action == "answer":
            answer = str(args.get("text", ""))[:400]
            turns.append(turn)
            break
        res, svc, pool = tools.run(sess, action, args)
        turn.update({"tool_service": svc, "pool": pool, "result": json.dumps(res)[:600]})
        turns.append(turn)
        msgs += [{"role": "assistant", "content": content},
                 {"role": "user", "content": "Tool result: " + json.dumps(res)}]
    return {"id": rec["id"], "task": rec["task"], "model": spec, "mode": "react", "query": query_for(rec),
            "image_bytes": nbytes, "turns": turns, "answer": answer, "wall": time.time() - t_start}


def run_plan(spec, rec, tools, max_tokens, extra):
    sess = Session(rec["image"], rec.get("to_play"))
    b64, nbytes = image_b64(rec["image"])
    msgs = [{"role": "system", "content": SYSTEM_PLAN},
            {"role": "user", "content": [{"type": "text", "text": "Question: " + query_for(rec)},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}]
    t_start = time.time()
    content, usage, lat, t0 = chat(spec, msgs, max_tokens, extra)
    obj = parse_json(content) or {}
    plan = obj.get("plan") or []
    steps, results = [], []
    for st in plan[:6]:
        action = str(st.get("action", "")).strip()
        if action == "answer":
            continue
        args = fill_defaults(action, st.get("args"), sess)
        res, svc, pool = tools.run(sess, action, args)
        steps.append({"action": action, "args": args, "sig": sig_of(action, args), "tool_service": svc, "pool": pool})
        results.append({"action": action, "result": res})
    msgs += [{"role": "assistant", "content": content},
             {"role": "user", "content": "Tool results: " + json.dumps(results)[:4000]}]
    c2, u2, lat2, t2 = chat(spec, msgs, max_tokens, extra)
    obj2 = parse_json(c2) or {}
    answer = str((obj2.get("args") or {}).get("text", c2))[:400]
    return {"id": rec["id"], "task": rec["task"], "model": spec, "mode": "plan", "query": query_for(rec),
            "image_bytes": nbytes, "plan_latency": lat, "plan_usage": usage, "steps": steps,
            "final_latency": lat2, "final_usage": u2, "answer": answer, "raw_plan": content[:400],
            "wall": time.time() - t_start}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="object,gomoku,go,navigation")
    ap.add_argument("--data", default=os.environ.get("QS_DATA", "data"))
    ap.add_argument("--out", default="traces")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", default="react", choices=["react", "plan"])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--extra", default="{}", help="JSON merged into the request body")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--katago", default="", help="JSON with binary, model, config, visits")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    tools = EdgeTools(device=a.device, katago=json.loads(a.katago) if a.katago else None)
    tag = a.model.replace(":", "_").replace("/", "_") + ("" if a.mode == "react" else "_plan")
    os.makedirs(os.path.join(a.out, tag), exist_ok=True)
    lock = threading.Lock()
    for task in a.tasks.split(","):
        recs = json.load(open(os.path.join(a.data, task, "index.json")))[a.offset:a.offset + a.limit]
        path = os.path.join(a.out, tag, f"{task}.jsonl")
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["id"] for l in open(path) if l.strip()}
        todo = [r for r in recs if r["id"] not in done]

        def work(rec):
            try:
                ep = (run_react if a.mode == "react" else run_plan)(a.model, rec, tools, a.max_tokens, extra)
            except Exception as e:  # noqa: BLE001
                ep = {"id": rec["id"], "task": rec["task"], "model": a.model, "mode": a.mode, "error": str(e)[:300]}
            with lock, open(path, "a") as f:
                f.write(json.dumps(ep) + "\n")
            return ep

        with ThreadPoolExecutor(a.workers) as ex:
            eps = list(ex.map(work, todo))
        errs = sum("error" in e for e in eps)
        print(f"{tag} {task}: {len(eps)} new episodes, {errs} errors", flush=True)


if __name__ == "__main__":
    main()
