"""Reference glasses-side client for the live runtime (what a RayNeo app or a phone relay must do).

Sends one captured frame and the wearer's question to the Jetson, waits for the verified answer, and
records device-side timestamps, so end-to-end latency includes Wi-Fi upload and download.

usage:
  python client_example.py --edge http://<jetson-ip>:8765 --task go --image frame.jpg --to-play black
  python client_example.py --edge http://<jetson-ip>:8765 --task object --image frame.jpg --target cup
  python client_example.py --edge http://<jetson-ip>:8765 --task navigation --image frame.jpg \
      --question "Is the way ahead clear?"
Appends one JSON line per query to --log.
"""
import argparse
import base64
import json
import time
import urllib.request


def ask(edge, task, image, question=None, to_play=None, target=None, wearer=0):
    with open(image, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    body = {"task": task, "image_b64": b64, "wearer": wearer}
    for k, v in (("question", question), ("to_play", to_play), ("target", target)):
        if v:
            body[k] = v
    data = json.dumps(body).encode()
    req = urllib.request.Request(edge.rstrip("/") + "/query", data=data, headers={"Content-Type": "application/json"})
    t_capture = time.time()  # on the glasses, take this at shutter time
    out = json.load(urllib.request.urlopen(req, timeout=300))
    t_shown = time.time()    # on the glasses, take this when the answer is rendered or spoken
    out.update({"t_capture": t_capture, "t_shown": t_shown, "e2e": t_shown - t_capture, "bytes": len(data)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", required=True)
    ap.add_argument("--task", required=True, choices=["object", "gomoku", "go", "navigation"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--question")
    ap.add_argument("--to-play")
    ap.add_argument("--target")
    ap.add_argument("--log", default="client_log.jsonl")
    a = ap.parse_args()
    out = ask(a.edge, a.task, a.image, a.question, a.to_play, a.target)
    with open(a.log, "a") as f:
        f.write(json.dumps(out) + "\n")
    print(f"answer: {out.get('answer')}\nend-to-end {out['e2e']:.2f} s, edge {out.get('latency', float('nan')):.2f} s, "
          f"request equivalence {out.get('equivalent')}")


if __name__ == "__main__":
    main()
