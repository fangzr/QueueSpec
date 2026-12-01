"""Select COCO val2017 frames as stand-ins for object finding and walking navigation.

Object finding: a frame that contains a small personal object; the query asks
where it is. Walking navigation: an indoor frame with obstacles; the query asks
whether the way ahead is clear and which way to walk.

usage: python make_coco.py --ann instances_val2017.json --out DATA_DIR --n 80
"""
import argparse
import json
import os
import random
import urllib.request

OBJECTS = ["cell phone", "cup", "remote", "bottle", "book", "laptop", "keyboard", "mouse",
           "scissors", "backpack", "handbag", "umbrella", "clock", "vase", "toothbrush"]
INDOOR = {"chair", "couch", "dining table", "bed", "tv", "refrigerator", "oven", "sink", "toilet", "potted plant"}
OBSTACLES = {"chair", "couch", "dining table", "person", "potted plant", "bed", "suitcase", "dog", "cat"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    d = json.load(open(a.ann))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {im["id"]: im for im in d["images"]}
    per_img = {}
    for an in d["annotations"]:
        if an.get("iscrowd"):
            continue
        per_img.setdefault(an["image_id"], []).append((cats[an["category_id"]], an["bbox"], an["area"]))
    obj_cands, nav_cands = [], []
    for iid, anns in per_img.items():
        im = imgs[iid]
        names = [n for n, _, _ in anns]
        img_area = im["width"] * im["height"]
        uniq = [o for o in OBJECTS if names.count(o) == 1]
        for o in uniq:
            box = next(b for n, b, ar in anns if n == o)
            frac = box[2] * box[3] / img_area
            if 0.004 < frac < 0.15:
                obj_cands.append((iid, o, box))
                break
        if len(INDOOR & set(names)) >= 1 and len(OBSTACLES & set(names)) >= 2 and len(anns) >= 4:
            nav_cands.append((iid, sorted(OBSTACLES & set(names))))
    rng.shuffle(obj_cands)
    rng.shuffle(nav_cands)
    used = set()
    out = {"object": [], "navigation": []}
    for task, cands in (("object", obj_cands), ("navigation", nav_cands)):
        dd = os.path.join(a.out, task)
        os.makedirs(dd, exist_ok=True)
        for c in cands:
            if len(out[task]) >= a.n:
                break
            iid = c[0]
            if iid in used:
                continue
            im = imgs[iid]
            path = os.path.join(dd, im["file_name"])
            if not os.path.exists(path):
                try:
                    urllib.request.urlretrieve(im["coco_url"], path)
                except Exception as e:  # noqa: BLE001
                    print("skip", iid, e)
                    continue
            used.add(iid)
            rec = {"id": f"{task}_{len(out[task]):03d}", "task": task, "image": path, "coco_id": iid,
                   "width": im["width"], "height": im["height"]}
            if task == "object":
                rec.update({"target": c[1], "gt_box": c[2]})
            else:
                rec.update({"obstacles": c[1]})
            out[task].append(rec)
        with open(os.path.join(dd, "index.json"), "w") as f:
            json.dump(out[task], f)
        print(task, len(out[task]))


if __name__ == "__main__":
    main()
