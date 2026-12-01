"""Edge tools for the AI-glasses tasks, executed for real on the GPU server.

Every call returns (result_dict, service_seconds, pool). Pools model the shared
edge: 'gpu' for neural perception and the Go engine, 'cpu' for board reading,
the Gomoku engine and the walking planner.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

COLS = "ABCDEFGHJKLMNOPQRST"  # Go/Gomoku column letters, no I
TOOL_POOL = {"detect_objects": "gpu", "estimate_depth": "gpu", "read_board": "cpu",
             "gomoku_best_move": "cpu", "go_analyze": "gpu", "plan_path": "cpu"}


def canonical(action: str, args: dict | None) -> str:
    """Canonical identifier-plus-argument signature used for exact-match verification."""
    args = args or {}
    if action == "detect_objects":
        cls = args.get("classes") or []
        if isinstance(cls, str):
            cls = [cls]
        return "detect_objects(" + ",".join(sorted({str(c).strip().lower() for c in cls})) + ")"
    if action == "read_board":
        return f"read_board({str(args.get('game', '')).strip().lower()})"
    if action == "answer":
        return "answer"
    return f"{action}()"


class Session:
    """Per-episode edge state: the frame and the last tool outputs."""

    def __init__(self, image_path: str, to_play: str | None = None):
        self.image_path = image_path
        self.to_play = to_play
        self.board = None
        self.game = None
        self.depth = None
        self.dets = None


class EdgeTools:
    def __init__(self, device: str = "cuda:0", katago: dict | None = None, yolo: str = "yolo11s.pt"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from ultralytics import YOLO

        self.torch = torch
        self.device = device
        self.yolo = YOLO(yolo)
        self.yolo.to(device)
        name = "depth-anything/Depth-Anything-V2-Small-hf"
        self.dproc = AutoImageProcessor.from_pretrained(name)
        self.dmodel = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()
        self.locks = {p: threading.Lock() for p in ("gpu", "cpu")}
        self.katago = KataGo(**katago) if katago else None
        # Warm-up so first-call latency does not enter the profiles.
        dummy = np.full((480, 640, 3), 128, np.uint8)
        self.yolo.predict(dummy, verbose=False)
        with torch.no_grad():
            self.dmodel(**self.dproc(images=dummy[..., ::-1], return_tensors="pt").to(device))

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)

    def run(self, sess: Session, action: str, args: dict | None):
        args = args or {}
        pool = TOOL_POOL.get(action, "cpu")
        fn = getattr(self, "_" + action, None)
        if fn is None:
            return {"error": f"unknown tool {action}"}, 0.0, pool
        with self.locks[pool]:
            t0 = time.perf_counter()
            try:
                res = fn(sess, args)
            except Exception as e:  # noqa: BLE001
                res = {"error": f"{type(e).__name__}: {e}"}
            self._sync()
            dt = time.perf_counter() - t0
        return res, dt, pool

    # ---------------- GPU tools ----------------
    def _detect_objects(self, sess, args):
        classes = args.get("classes") or []
        if isinstance(classes, str):
            classes = [classes]
        names = self.yolo.names
        want = {i for i, n in names.items() if not classes or n in {c.lower() for c in classes}}
        img = cv2.imread(sess.image_path)
        h, w = img.shape[:2]
        r = self.yolo.predict(img, verbose=False, conf=0.25, classes=sorted(want) if want else None)[0]
        out = []
        for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            cx = (b[0] + b[2]) / 2 / w
            side = "left" if cx < 0.38 else ("right" if cx > 0.62 else "center")
            area = (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
            out.append({"class": names[int(c)], "side": side, "size": round(area, 3), "conf": round(s, 2)})
        out.sort(key=lambda o: -o["conf"])
        sess.dets = out
        return {"objects": out[:8], "count": len(out)}

    def _estimate_depth(self, sess, args):
        img = cv2.imread(sess.image_path)
        inp = self.dproc(images=img[..., ::-1], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            pred = self.dmodel(**inp).predicted_depth[0].float().cpu().numpy()
        pred = cv2.resize(pred, (img.shape[1], img.shape[0]))
        near = (pred - pred.min()) / max(1e-6, pred.max() - pred.min())  # relative nearness, 1 = closest
        h, w = near.shape
        band = near[int(h * 0.45):, :]
        thirds = np.array_split(band, 3, axis=1)
        def word(v):
            return "very close" if v > 0.8 else ("close" if v > 0.6 else "clear")
        sectors = {k: float(np.percentile(t, 90)) for k, t in zip(("left", "center", "right"), thirds)}
        sess.depth = sectors
        return {k: {"nearness": round(v, 2), "status": word(v)} for k, v in sectors.items()}

    def _go_analyze(self, sess, args):
        if sess.board is None or sess.game != "go":
            return {"error": "call read_board(game='go') first"}
        to_play = (args.get("to_play") or sess.to_play or "black").lower()
        if self.katago is None:
            return {"error": "go engine unavailable"}
        return self.katago.analyze(sess.board, to_play)

    # ---------------- CPU tools ----------------
    def _read_board(self, sess, args):
        game = str(args.get("game", "")).lower()
        n = 15 if game == "gomoku" else 19
        img = cv2.imread(sess.image_path)
        if os.environ.get("GLASS_REAL_BOARD"):  # real X3 Pro photos of the 19-line board
            from tools.real_board import read_board_real
            n = 19
            board, info = read_board_real(img, n)
            if board is None:
                return {"error": "board not readable: " + info["reason"]}
        else:
            board = read_board_cv(img, n)
        sess.board, sess.game = board, game
        rows = ["".join(".XO"[v] for v in row) for row in board]
        return {"game": game, "size": n, "black": int((board == 1).sum()), "white": int((board == 2).sum()),
                "rows": rows}

    def _gomoku_best_move(self, sess, args):
        if sess.board is None or sess.game != "gomoku":
            return {"error": "call read_board(game='gomoku') first"}
        to_play = (args.get("to_play") or sess.to_play or "black").lower()
        me = 1 if to_play == "black" else 2
        mv, score = gomoku_search(sess.board, me)
        if mv is None:
            return {"error": "no legal move"}
        y, x = mv
        return {"move": f"{COLS[x]}{sess.board.shape[0] - y}", "score": round(float(score), 1)}

    def _plan_path(self, sess, args):
        if sess.depth is None:
            return {"error": "call estimate_depth first"}
        d = sess.depth
        blocked = {k: v > 0.6 for k, v in d.items()}
        people = [o for o in (sess.dets or []) if o["class"] == "person"]
        if not blocked["center"]:
            direction = "straight ahead"
        elif not blocked["left"] and (blocked["right"] or d["left"] <= d["right"]):
            direction = "veer left"
        elif not blocked["right"]:
            direction = "veer right"
        else:
            direction = "stop, path blocked"
        hazards = sorted({o["class"] for o in (sess.dets or []) if o["side"] == "center"})
        return {"direction": direction, "hazards_center": hazards, "people": len(people)}


def read_board_cv(img, n):
    """Find the wooden board, rectify it, and classify every intersection."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (8, 50, 150), (35, 200, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(approx) != 4:
        rect = cv2.minAreaRect(c)
        approx = cv2.boxPoints(rect).reshape(-1, 1, 2)
    pts = approx.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    ordered = np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])
    S = 900
    M = cv2.getPerspectiveTransform(ordered, np.float32([[0, 0], [S, 0], [S, S], [0, S]]))
    warp = cv2.warpPerspective(img, M, (S, S))
    whsv = cv2.cvtColor(warp, cv2.COLOR_BGR2HSV)
    margin = S * 0.06
    step = (S - 2 * margin) / (n - 1)
    r = max(2, int(step * 0.22))
    board = np.zeros((n, n), np.int8)
    for y in range(n):
        for x in range(n):
            cx, cy = int(round(margin + x * step)), int(round(margin + y * step))
            patch = whsv[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3)
            v, sat = float(np.median(patch[:, 2])), float(np.median(patch[:, 1]))
            if v < 95:
                board[y, x] = 1
            elif sat < 45 and v > 150:
                board[y, x] = 2
    return board


def _line_score(b, y, x, color):
    n = b.shape[0]
    total = 0.0
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt, open_ends = 1, 0
        for sgn in (1, -1):
            k = 1
            while True:
                yy, xx = y + sgn * dy * k, x + sgn * dx * k
                if 0 <= yy < n and 0 <= xx < n and b[yy, xx] == color:
                    cnt += 1
                    k += 1
                    continue
                if 0 <= yy < n and 0 <= xx < n and b[yy, xx] == 0:
                    open_ends += 1
                break
        if cnt >= 5:
            total += 1e6
        elif cnt == 4:
            total += 1e5 if open_ends == 2 else (1e4 if open_ends == 1 else 0)
        elif cnt == 3:
            total += 5e3 if open_ends == 2 else (500 if open_ends == 1 else 0)
        elif cnt == 2:
            total += 200 if open_ends == 2 else (20 if open_ends == 1 else 0)
        else:
            total += 5 * open_ends
    return total


def _candidates(b, dist=2):
    n = b.shape[0]
    if not b.any():
        return [(n // 2, n // 2)]
    occ = np.argwhere(b != 0)
    cand = set()
    for y, x in occ:
        for dy in range(-dist, dist + 1):
            for dx in range(-dist, dist + 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < n and 0 <= xx < n and b[yy, xx] == 0:
                    cand.add((yy, xx))
    return list(cand)


def gomoku_search(b, me, width=14):
    """Depth-2 search: maximize own threat minus the opponent's best reply."""
    opp = 3 - me
    def move_value(board, y, x, c):
        return _line_score(board, y, x, c) + 0.9 * _line_score(board, y, x, 3 - c)
    cands = sorted(_candidates(b), key=lambda m: -move_value(b, m[0], m[1], me))[:width]
    best, best_v = None, -1e18
    for y, x in cands:
        b[y, x] = me
        if _line_score(b, y, x, me) >= 1e6:
            b[y, x] = 0
            return (y, x), 1e6
        replies = sorted(_candidates(b), key=lambda m: -move_value(b, m[0], m[1], opp))[:width]
        worst = max((move_value(b, ry, rx, opp) for ry, rx in replies), default=0.0)
        v = move_value(b, y, x, me) * 0 + _line_score(b, y, x, me) - 0.8 * worst
        b[y, x] = 0
        if v > best_v:
            best, best_v = (y, x), v
    return best, best_v


class KataGo:
    """Persistent KataGo analysis-engine process."""

    def __init__(self, binary: str, model: str, config: str, visits: int = 200):
        self.visits = visits
        self.proc = subprocess.Popen([binary, "analysis", "-model", model, "-config", config],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.lock = threading.Lock()
        self.qid = 0
        self.analyze(np.zeros((19, 19), np.int8), "black")  # warm-up

    def analyze(self, board, to_play):
        n = board.shape[0]
        stones = [["B" if v == 1 else "W", f"{COLS[x]}{n - y}"] for y, x in np.argwhere(board != 0) for v in [board[y, x]]]
        with self.lock:
            self.qid += 1
            q = {"id": str(self.qid), "initialStones": stones, "moves": [], "rules": "chinese", "komi": 7.5,
                 "boardXSize": n, "boardYSize": n, "initialPlayer": "B" if to_play == "black" else "W",
                 "maxVisits": self.visits}
            self.proc.stdin.write(json.dumps(q) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("katago exited")
                r = json.loads(line)
                if r.get("id") == str(self.qid) and "moveInfos" in r:
                    break
        mi = sorted(r["moveInfos"], key=lambda m: m.get("order", 0))[:3]
        root = r.get("rootInfo", {})
        return {"to_play": to_play, "top_moves": [{"move": m["move"], "winrate": round(m["winrate"], 3)} for m in mi],
                "black_winrate": round(root.get("winrate", 0.5) if to_play == "black" else 1 - root.get("winrate", 0.5), 3),
                "score_lead_black": round(root.get("scoreLead", 0.0) * (1 if to_play == "black" else -1), 1)}
