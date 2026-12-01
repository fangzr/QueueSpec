"""Select 80 walking-navigation frames from two first-person corridor walks recorded with RayNeo glasses.

Input: candidate frames (sharpest frame of every 3 s window, 720x960, from the lab's Lift27 recordings in a
university building), listed in <cand>/candidates.json. Steps:
  1. drop frames that show a person (YOLO11s, conf >= 0.35, box >= 0.5% of the frame), for privacy;
  2. drop the blurriest quarter (variance of the Laplacian);
  3. drop near-duplicates of the previous kept frame of the same walk (standing still);
  4. pick 80 frames evenly spaced in time, split between the walks in proportion to what remains.
Output: <out>/<id>.jpg, <out>/index.json in the format of the other tasks, and contact_sheet.jpg.

usage: python tasks/make_nav_rayneo.py --cand data/nav_rayneo_candidates \
           --out data/navigation_rayneo --yolo weights/yolo11s.pt
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yolo", default="weights/yolo11s.pt")
    ap.add_argument("--n", type=int, default=80)
    a = ap.parse_args()
    from ultralytics import YOLO
    yolo = YOLO(a.yolo)
    cands = json.load(open(os.path.join(a.cand, "candidates.json")))
    for c in cands:
        c["path"] = os.path.join(a.cand, c["file"].replace("/tmp/glassspec_nav/", ""))
        img = cv2.imread(c["path"])
        h, w = img.shape[:2]
        r = yolo.predict(img, verbose=False, conf=0.35, classes=[0])[0]
        areas = [(b[2] - b[0]) * (b[3] - b[1]) / (w * h) for b in r.boxes.xyxy.tolist()]
        c["person"] = any(x >= 0.005 for x in areas)
        c["thumb"] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(float)
    sharp_cut = float(np.percentile([c["sharp"] for c in cands], 25))
    kept = {"correct": [], "corrected": []}
    stats = {"candidates": len(cands), "person": 0, "blur": 0, "duplicate": 0}
    for c in cands:
        if c["person"]:
            stats["person"] += 1
            continue
        if c["sharp"] < sharp_cut:
            stats["blur"] += 1
            continue
        prev = kept[c["route"]][-1] if kept[c["route"]] else None
        if prev is not None and np.abs(c["thumb"] - prev["thumb"]).mean() < 6.0:
            stats["duplicate"] += 1
            continue
        kept[c["route"]].append(c)
    total = sum(len(v) for v in kept.values())
    quota = {k: round(a.n * len(v) / total) for k, v in kept.items()}
    quota["corrected"] = a.n - quota["correct"]
    chosen = []
    for route, lst in kept.items():
        idx = np.linspace(0, len(lst) - 1, quota[route]).round().astype(int)
        chosen += [lst[i] for i in sorted(set(idx))]
    chosen.sort(key=lambda c: (c["route"] != "correct", c["t_s"]))
    os.makedirs(a.out, exist_ok=True)
    index = []
    for i, c in enumerate(chosen):
        rid = f"navigation_{i:03d}"
        dst = os.path.join(a.out, rid + ".jpg")
        shutil.copyfile(c["path"], dst)
        h, w = cv2.imread(dst).shape[:2]
        index.append({"id": rid, "task": "navigation", "image": dst, "source": "RayNeo glasses, Lift27 walk",
                      "walk": c["route"], "t_s": c["t_s"], "width": w, "height": h, "obstacles": []})
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=0)
    thumbs = [cv2.resize(cv2.imread(r["image"]), (120, 160)) for r in index]
    rows = [np.hstack(thumbs[j:j + 10] + [np.zeros_like(thumbs[0])] * (10 - len(thumbs[j:j + 10])))
            for j in range(0, len(thumbs), 10)]
    cv2.imwrite(os.path.join(a.out, "contact_sheet.jpg"), np.vstack(rows))
    stats.update({"kept_correct": len(kept["correct"]), "kept_corrected": len(kept["corrected"]),
                  "chosen": len(index), "chosen_per_walk": {k: sum(r["walk"] == k for r in index) for k in kept},
                  "sharp_cut": sharp_cut})
    json.dump(stats, open(os.path.join(a.out, "selection_stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
