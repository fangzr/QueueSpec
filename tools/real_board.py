"""Read a physical Go or Gomoku board from one first-person RayNeo X3 Pro photo (CPU only).

The yellow surface gives a first rectification. Grid intersections fit a homography, and a second rectification
uses that fit. Stones are found as round blobs that differ from the local board surface, then assigned to their
nearest intersection, so a stone placed slightly off a line is still read. Photos without a whole, readable board
are rejected instead of guessed.
"""
import cv2
import numpy as np


def _quad(img):
    h, w = img.shape[:2]
    sm = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (15, 165, 105), (31, 255, 255))
    k = max(3, int(0.006 * max(h, w))) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * k, 4 * k)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, "no_board"
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.04 * sm.shape[0] * sm.shape[1]:
        return None, "too_small"
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    q = None
    for eps in np.linspace(0.008, 0.09, 42):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            q = a.reshape(4, 2).astype(np.float32)
            break
    if q is None:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    q = q * 2.0
    ctr = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0), "ok"


def _fit_axis(p, n, size):
    p = np.convolve(p, np.ones(3) / 3, mode="same")
    k = np.arange(n)
    best, arg = -1.0, None
    for step in np.arange(size * 0.040, size / (n - 1) + 0.01, 0.5):
        offs = np.arange(size * 0.005, size - step * (n - 1) - size * 0.005, 1.0)
        if len(offs) == 0:
            continue
        idx = np.round(offs[:, None] + step * k).astype(int)
        good = idx[:, -1] < size
        if good.any():
            v = p[idx[good]].mean(1)
            i = int(np.argmax(v))
            if v[i] > best:
                best, arg = float(v[i]), (float(offs[good][i]), float(step))
    return arg


def _cross(gray, step):
    k = max(5, int(step * 0.35)) | 1
    h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((k, 1), np.uint8)).astype(np.float32)
    v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, k), np.uint8)).astype(np.float32)
    ln = max(5, int(step * 0.7)) | 1
    return cv2.GaussianBlur(np.sqrt(cv2.blur(h, (ln, 1)) * cv2.blur(v, (1, ln))), (3, 3), 0)


def _project(H, pts):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


def _refine(cross, H, ideal, step, size):
    thr = max(2.0, 0.6 * float(np.percentile(cross, 97)))
    inliers = 0
    for frac in (0.40, 0.24, 0.13):
        win = max(2, int(round(step * frac)))
        src, dst = [], []
        for u, p in zip(ideal, _project(H, ideal)):
            x, y = int(round(p[0])), int(round(p[1]))
            if x - win < 0 or y - win < 0 or x + win >= size or y + win >= size:
                continue
            patch = cross[y - win:y + win + 1, x - win:x + win + 1]
            if float(patch.max()) < thr:
                continue
            dy, dx = np.unravel_index(int(np.argmax(patch)), patch.shape)
            src.append(u)
            dst.append((x - win + dx, y - win + dy))
        if len(src) < 40:
            return None, 0
        N, inl = cv2.findHomography(np.float64(src), np.float64(dst), cv2.RANSAC, max(2.0, step * 0.09))
        if N is None:
            return None, 0
        H, inliers = N, int(inl.sum())
    return H, inliers


def _stones(warp, grid, step, n):
    hsv = cv2.cvtColor(warp, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    surf = (cv2.inRange(hsv, (12, 90, 60), (34, 255, 255)) > 0).astype(np.float32)
    kb = int(step * 2.6) | 1
    weight = np.maximum(cv2.blur(surf, (kb, kb)), 1e-3)
    Vbg, Sbg = cv2.blur(V * surf, (kb, kb)) / weight, cv2.blur(S * surf, (kb, kb)) / weight
    # Stones are unsaturated against the yellow board even in shadow; brightness then separates the two colors.
    low = S < 0.62 * Sbg
    black = ((low & (V < 0.70 * Vbg)) | (V < 0.45 * Vbg)).astype(np.float32)
    white = (low & (V >= 0.70 * Vbg)).astype(np.float32)
    a, b = int(max(0, grid[..., 1].min())), int(min(warp.shape[0], grid[..., 1].max()))
    c, d = int(max(0, grid[..., 0].min())), int(min(warp.shape[1], grid[..., 0].max()))
    covered = float(np.mean(np.maximum(np.maximum(surf, black), white)[a:b, c:d]))
    if covered < 0.90:
        return None, covered
    rad = max(3, int(round(0.40 * step)))
    yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
    disk = (xx * xx + yy * yy <= rad * rad).astype(np.float32)
    disk /= disk.sum()
    nms = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.55 * step) + 1, 2 * int(0.55 * step) + 1))
    found = []
    for color, m in ((1, black), (2, white)):
        score = cv2.filter2D(m, -1, disk, borderType=cv2.BORDER_REPLICATE)
        peak = ((score >= cv2.dilate(score, nms) - 1e-6) & (score >= 0.70)).astype(np.uint8)
        count, _, _, cents = cv2.connectedComponentsWithStats(peak, connectivity=8)
        for x, y in cents[1:]:  # a flat peak is one stone, so keep its centroid only
            px, py = int(round(x)), int(round(y))
            found.append((float(score[py, px]), float(x), float(y), color))
    board = np.zeros((n, n), np.int8)
    g = grid.reshape(-1, 2)
    for _, x, y, color in sorted(found, reverse=True):
        dist = np.hypot(g[:, 0] - x, g[:, 1] - y)
        idx = int(np.argmin(dist))
        if dist[idx] <= 0.75 * step:
            j, i = np.unravel_index(idx, (n, n))
            if board[j, i] == 0:
                board[j, i] = color
    return board, covered


def read_board_real(img, n=19, size=800):
    """Return (board, info). board is an n x n int8 array: 0 empty, 1 black, 2 white. None if not readable."""
    h, w = img.shape[:2]
    s = 1280.0 / max(h, w)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    q, why = _quad(small)
    if q is None:
        return None, {"reason": why}
    corners = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    W1 = cv2.getPerspectiveTransform(q, corners)
    warp = cv2.warpPerspective(small, W1, (size, size), flags=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    lines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)).astype(np.float32)
    fx, fy = _fit_axis(lines.mean(0), n, size), _fit_axis(lines.mean(1), n, size)
    if fx is None or fy is None:
        return None, {"reason": "no_grid"}
    step = 0.5 * (fx[1] + fy[1])
    ii, jj = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64))
    ideal = np.stack([ii.ravel(), jj.ravel()], 1)
    H0 = np.array([[fx[1], 0, fx[0]], [0, fy[1], fy[0]], [0, 0, 1]], dtype=np.float64)
    H, inliers = _refine(_cross(gray, step), H0, ideal, step, size)
    if H is None or inliers < 100:
        return None, {"reason": "weak_grid", "inliers": inliers}
    m = 0.75
    outer = np.array([[-m, -m], [n - 1 + m, -m], [n - 1 + m, n - 1 + m], [-m, n - 1 + m]])
    q2 = _project(np.linalg.inv(W1) @ H, outer)
    edge = _project(np.linalg.inv(W1) @ H, np.array([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]], dtype=np.float64))
    if edge[:, 0].min() < 0 or edge[:, 1].min() < 0 or edge[:, 0].max() >= small.shape[1] or \
            edge[:, 1].max() >= small.shape[0]:
        return None, {"reason": "cut_off", "inliers": inliers}
    W2 = cv2.getPerspectiveTransform(q2.astype(np.float32), corners)
    warp = cv2.warpPerspective(small, W2, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    step = (size - 1) / (n - 1 + 2 * m)
    H2 = np.array([[step, 0, m * step], [0, step, m * step], [0, 0, 1]], dtype=np.float64)
    H, inliers = _refine(_cross(gray, step), H2, ideal, step, size)
    if H is None or inliers < 250:
        return None, {"reason": "weak_grid", "inliers": inliers}
    grid = _project(H, ideal).reshape(n, n, 2)
    if grid.min() < -0.02 * size or grid.max() > 1.02 * size:
        return None, {"reason": "grid_outside", "inliers": inliers}
    board, covered = _stones(warp, grid, step, n)
    if board is None:
        return None, {"reason": "not_board", "inliers": inliers, "covered": covered}
    return board, {"reason": "ok", "inliers": inliers, "step": step, "warp": warp, "grid": grid, "size": size}
