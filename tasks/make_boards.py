"""Render Gomoku (15x15) and Go (19x19) board photos with exact ground truth.

Each sample: a JPEG frame as the glasses would capture it (board on a table,
mild perspective, lighting noise) plus a JSON record with the board matrix,
the player to move and the four board corners.

usage: python make_boards.py --out DATA_DIR --n 80 --seed 0
"""
import argparse
import json
import os
import random

import cv2
import numpy as np

W, H = 960, 720


def gomoku_position(rng, n=15):
    b = np.zeros((n, n), np.int8)
    moves = rng.randint(8, 36)
    c = n // 2
    color = 1
    for _ in range(moves):
        for _ in range(50):
            if b.any():
                ys, xs = np.nonzero(b)
                k = rng.randrange(len(ys))
                y = int(np.clip(ys[k] + rng.randint(-2, 2), 0, n - 1))
                x = int(np.clip(xs[k] + rng.randint(-2, 2), 0, n - 1))
            else:
                y, x = c, c
            if b[y, x] == 0:
                b[y, x] = color
                break
        if five_in_row(b):
            b[y, x] = 0
            continue
        color = 3 - color
    return b, color  # color = side to move (1 black, 2 white)


def five_in_row(b):
    n = b.shape[0]
    for y in range(n):
        for x in range(n):
            v = b[y, x]
            if not v:
                continue
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                k = 1
                while k < 5:
                    yy, xx = y + dy * k, x + dx * k
                    if not (0 <= yy < n and 0 <= xx < n) or b[yy, xx] != v:
                        break
                    k += 1
                if k >= 5:
                    return True
    return False


def go_neighbors(y, x, n):
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yy, xx = y + dy, x + dx
        if 0 <= yy < n and 0 <= xx < n:
            yield yy, xx


def go_group(b, y, x):
    color = b[y, x]
    stack, seen, libs = [(y, x)], {(y, x)}, set()
    while stack:
        cy, cx = stack.pop()
        for yy, xx in go_neighbors(cy, cx, b.shape[0]):
            if b[yy, xx] == 0:
                libs.add((yy, xx))
            elif b[yy, xx] == color and (yy, xx) not in seen:
                seen.add((yy, xx))
                stack.append((yy, xx))
    return seen, libs


def go_position(rng, n=19):
    """Random but legal-looking game with captures and no suicide."""
    b = np.zeros((n, n), np.int8)
    color = 1
    moves = rng.randint(30, 140)
    for _ in range(moves):
        for _ in range(60):
            y = int(np.clip(rng.gauss(n / 2, n / 4.2), 0, n - 1))
            x = int(np.clip(rng.gauss(n / 2, n / 4.2), 0, n - 1))
            if b[y, x]:
                continue
            b[y, x] = color
            other = 3 - color
            for yy, xx in go_neighbors(y, x, n):
                if b[yy, xx] == other:
                    grp, libs = go_group(b, yy, xx)
                    if not libs:
                        for gy, gx in grp:
                            b[gy, gx] = 0
            _, libs = go_group(b, y, x)
            if not libs:
                b[y, x] = 0
                continue
            break
        color = 3 - color
    return b, color


def render(board, rng):
    n = board.shape[0]
    img = np.zeros((H, W, 3), np.uint8)
    table = np.array([rng.randint(60, 110), rng.randint(70, 120), rng.randint(90, 150)], np.uint8)
    img[:] = table
    img = (img.astype(np.float32) + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 4, img.shape)).clip(0, 255).astype(np.uint8)
    S = 900
    canvas = np.zeros((S, S, 3), np.uint8)
    wood = np.array([rng.randint(95, 125), rng.randint(170, 195), rng.randint(215, 235)], np.uint8)  # BGR
    canvas[:] = wood
    grain = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 6, (S, 1, 1))
    canvas = (canvas.astype(np.float32) + grain).clip(0, 255).astype(np.uint8)
    margin = S * 0.06
    step = (S - 2 * margin) / (n - 1)
    for i in range(n):
        p = int(round(margin + i * step))
        cv2.line(canvas, (int(margin), p), (int(S - margin), p), (30, 30, 30), 2, cv2.LINE_AA)
        cv2.line(canvas, (p, int(margin)), (p, int(S - margin)), (30, 30, 30), 2, cv2.LINE_AA)
    r = int(step * 0.46)
    for y in range(n):
        for x in range(n):
            v = board[y, x]
            if not v:
                continue
            cx, cy = int(round(margin + x * step)), int(round(margin + y * step))
            if v == 1:
                cv2.circle(canvas, (cx, cy), r, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx - r // 3, cy - r // 3), max(2, r // 5), (90, 90, 90), -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx, cy), r, (235, 235, 235), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r, (120, 120, 120), 1, cv2.LINE_AA)
    # Perspective placement on the table.
    cxm, cym = W / 2 + rng.uniform(-40, 40), H / 2 + rng.uniform(-20, 30)
    half = rng.uniform(270, 320)
    tilt = rng.uniform(0.0, 0.12) * half
    dst = np.float32([[cxm - half + tilt, cym - half * 0.92], [cxm + half - tilt, cym - half * 0.92],
                      [cxm + half + rng.uniform(-8, 8), cym + half * 0.92], [cxm - half + rng.uniform(-8, 8), cym + half * 0.92]])
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, M, (W, H))
    mask = cv2.warpPerspective(np.full((S, S), 255, np.uint8), M, (W, H))
    img[mask > 0] = warped[mask > 0]
    gain = rng.uniform(0.85, 1.15)
    img = (img.astype(np.float32) * gain).clip(0, 255).astype(np.uint8)
    return img, dst.tolist(), margin / S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for game in ("gomoku", "go"):
        d = os.path.join(a.out, game)
        os.makedirs(d, exist_ok=True)
        recs = []
        for i in range(a.n):
            board, to_play = (gomoku_position(rng) if game == "gomoku" else go_position(rng))
            img, corners, margin = render(board, rng)
            fn = f"{game}_{i:03d}.jpg"
            cv2.imwrite(os.path.join(d, fn), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            recs.append({"id": f"{game}_{i:03d}", "task": game, "image": os.path.join(d, fn),
                         "board": board.tolist(), "to_play": "black" if to_play == 1 else "white",
                         "corners": corners, "margin": margin, "size": int(board.shape[0])})
        with open(os.path.join(d, "index.json"), "w") as f:
            json.dump(recs, f)
        print(game, len(recs))


if __name__ == "__main__":
    main()
