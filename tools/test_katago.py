"""Smoke test: start KataGo through the EdgeTools wrapper and time a few analyses."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.edge_tools import KataGo  # noqa: E402

D = os.environ.get("KATAGO_DIR", "third_party/katago")
kg = KataGo(binary=f"{D}/katago", model=f"{D}/b18.bin.gz",
            config=os.path.join(os.path.dirname(__file__), "katago_glasses.cfg"), visits=200)
recs = json.load(open(os.path.join(os.environ.get("QS_DATA", "data"), "go", "index.json")))[:5]
for r in recs:
    t0 = time.perf_counter()
    out = kg.analyze(np.array(r["board"], np.int8), r["to_play"])
    print(r["id"], f"{time.perf_counter() - t0:.3f}s", out)
