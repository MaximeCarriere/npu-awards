"""Round 1 of the dodgeball sprint: one camera each, looking ahead, every chip reading all 60 of its images a
second. What differs is only how soon each chip answers one image (its measured time per image, one at a time).

    python round1.py OUT.json             # 20 races per chip, about 1 minute
"""
import json, os, statistics as st, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dodge_race as D                     # noqa: E402
from dodge import CAM_HZ, N_BALLS, Race    # noqa: E402


def setup(c):
    """One camera: the chip's time per image for one stream, one image at a time, at its measured spread."""
    det = json.load(open(D.R / c["d"] / f"{c['det']}.json")); g1 = json.load(open(D.R / c["d"] / f"{c['g1']}.json"))
    sp = D.R / c["d"] / f"{c['det']}-streams.json"
    rows = json.load(open(sp))["streams"] if sp.exists() else [{"k": 1, "fps": det["max_fps"], "p50_ms": det["latency_ms"]["p50"]}]
    row = min(rows, key=lambda r: abs(r["k"] - 1))
    p50, fps = row["p50_ms"], row["fps"]
    if "latency_ms_max_rate_sequential" in det:        # a pipelined harness: one image at a time, as the other chips' one stream
        p50, fps = det["latency_ms_max_rate_sequential"]["p50"], det["max_fps_sequential"]
    base = np.asarray(det["samples_ms"]); det_ms = (base * (p50 / np.median(base))).tolist()
    return det_ms, g1["samples_ms"], min(CAM_HZ, fps), p50


def one(a):
    i, seed = a; det, walk, hz, _ = setup(D.CHIPS[i])
    return i, seed, Race(1, det, walk, seed=seed, cam_hz=hz).run()["hits"]


if __name__ == "__main__":
    NS = int(os.environ.get("SEEDS", "20"))
    with Pool(int(os.environ.get("PROCS", "8"))) as p:
        res = p.map(one, [(i, s) for i in range(len(D.CHIPS)) for s in range(1, NS + 1)])
    out = {}
    for i, c in enumerate(D.CHIPS):
        h = [r for (j, s, r) in sorted(res, key=lambda x: x[1]) if j == i]; _, _, hz, p50 = setup(c)
        out[c["brand"]] = dict(det_p50_ms=round(p50, 1), cam_hz=round(hz, 1), avoided=[N_BALLS - x for x in h])
    for b, v in sorted(out.items(), key=lambda kv: -st.mean(kv[1]["avoided"])):
        print(f"{b:10s} {v['det_p50_ms']:5.1f} ms per image: {st.mean(v['avoided']):.2f} ± {st.stdev(v['avoided']):.1f} balls avoided out of {N_BALLS}")
    Path(sys.argv[1]).write_text(json.dumps(dict(races=NS, chips=out), indent=1))
