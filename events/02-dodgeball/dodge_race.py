"""Round 2 of the dodgeball sprint: each chip gets as many cameras as it can read, from its measurements in
results/timings, and its robot runs the 20 races; then the replay's data and the per-race results.

For each chip:
- cameras: the most images a second its accelerator read with the detector over 1 to 6 parallel streams
  (det-*-streams.json): one 60 images/s camera per 60 images a second, 1 to 6;
- time per image: its measured times at that load (for one camera, one image at a time);
- the walking AI's delay: its measured times for one walking step.

    python dodge_race.py OUTDIR            # OUTDIR/race.json + lane-*.json: the replay; OUTDIR/races.json: every race
    SEEDS=20 REC=10 (defaults): 20 races, race 10 recorded for the replay. About 2 minutes on 8 cores.
"""
import base64
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dodge import BALL_M, BALL_R, CAM_HZ, FOV, HIT_PENALTY, N_BALLS, NB, RANGE, THROW_D, THROW_V, Race, throws  # noqa: E402

R = HERE / "results" / "timings"
CHIPS = [   # id, brand, the accelerator, timings folder, detector file, walking-AI file, colour
    dict(id="qcs", brand="Qualcomm", npu="QCS8300 · Hexagon NPU (FP16)", d="qcs", det="det-v8-qnn", g1="g1-qnn", color="#3253dc"),
    dict(id="deepx", brand="DeepX", npu="DX-M1 NPU card (INT8)", d="deepx", det="det-v8-dx", g1="g1-dx", color="#e8590c"),
    dict(id="jetson", brand="NVIDIA", npu="Jetson Orin Nano · GPU (FP16; no NPU)", d="jetson", det="det-v8-trt", g1="g1-trt", color="#76b900"),
    dict(id="hailo", brand="Hailo", npu="Hailo-8L on a Raspberry Pi 5 (INT8)", d="pi", det="det-v8-hailo", g1="g1-hailo", color="#c51a4a"),
    dict(id="rk", brand="Rockchip", npu="RK3588 NPU (INT8)", d="rk", det="det-v8-rknn", g1="g1-rknn", color="#7c3aed"),
    # Synaptics: its own prebuilt YOLOv8n, run through our capture loop with NPU and CPU clock floors (see the note in the file)
    dict(id="coral", brand="Synaptics", npu="Astra SL2610 · Torq NPU (INT8)", d="coral", det="det-v8o-torq", g1="g1-torq", color="#0e9aa7"),
]


def load(c):
    """The chip's cameras, times per image and walking-AI delays, from its measurements."""
    det = json.load(open(R / c["d"] / f"{c['det']}.json")); g1 = json.load(open(R / c["d"] / f"{c['g1']}.json"))
    sp = R / c["d"] / f"{c['det']}-streams.json"
    rows = json.load(open(sp))["streams"] if sp.exists() else [{"k": 1, "fps": det["max_fps"], "p50_ms": det["latency_ms"]["p50"]}]
    top = max(r["fps"] for r in rows)
    best = min((r for r in rows if r["fps"] >= 0.98 * top), key=lambda r: r["k"])   # fewest streams within 2% of the top rate
    cams = int(min(6, max(1, best["fps"] // CAM_HZ))); cam_hz = min(CAM_HZ, best["fps"] / cams)
    if cams == 1 and best.get("pipelined") and det.get("max_fps_sequential", 0) >= CAM_HZ:   # one camera needs no pipeline: one image at a time
        best = dict(best, p50_ms=det["latency_ms_max_rate_sequential"]["p50"])
    base = np.asarray(det["samples_ms"]); det_ms = base * (best["p50_ms"] / np.median(base))   # the measured spread, at that load's median
    ck = R / c["d"] / f"{c['det']}.out.check.json"
    check = json.load(open(ck)) if ck.exists() else None
    if check and check["agree"] == 0:        # a build that answers wrongly sees nothing: its robot would be blind
        cams = 0
    return dict(check=check, cams=cams, cam_hz=cam_hz, det_ms=det_ms.tolist(), det=dict(p50=best["p50_ms"], p99=float(np.percentile(det_ms, 99))), fps=best["fps"],
                streams=best["k"], walk_ms=g1["samples_ms"], walk=g1["latency_ms"])


def one(args):
    i, seed = args; m = load(CHIPS[i])
    return i, seed, Race(m["cams"], m["det_ms"], m["walk_ms"], seed=seed, cam_hz=m["cam_hz"]).run()


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    NS, REC = int(os.environ.get("SEEDS", "20")), int(os.environ.get("REC", "10"))
    with Pool(int(os.environ.get("PROCS", "8"))) as p:
        res = p.map(one, [(i, s) for i in range(len(CHIPS)) for s in range(1, NS + 1)])
    lanes, races = [], {}
    for i, c in enumerate(CHIPS):
        m = load(c); runs = [r for (j, s, r) in sorted(res, key=lambda x: x[1]) if j == i]
        rec = next(r for (j, s, r) in res if j == i and s == REC)
        (out / f"lane-{c['id']}.json").write_text(json.dumps({"f32": base64.b64encode(rec["frames"].astype("<f4").tobytes()).decode()}))
        races[c["brand"]] = dict(cams=m["cams"], avoided=[N_BALLS - r["hits"] for r in runs], falls=[r["falls"] for r in runs])
        agg = lambda k: float(np.mean([r[k] for r in runs if r[k] is not None]))
        lanes.append(dict(**{k: v for k, v in c.items() if k not in ("d", "det", "g1")}, check=m["check"], cams=m["cams"], cam_hz=round(m["cam_hz"], 1), streams=m["streams"], fps=round(m["fps"], 1),
                          det_p50=round(m["det"]["p50"], 2), det_p99=round(m["det"]["p99"], 2), walk_p50=round(m["walk"]["p50"], 3), walk_max=round(m["walk"]["max"], 2),
                          race=dict(finish=rec["finish"], score=rec["score"], hits=rec["hits"], falls=rec["falls"], seen=rec["balls_seen"], unseen=rec["balls_unseen"],
                                    frames=int(len(rec["frames"])), events=sorted(rec["events"], key=lambda e: e["t"])),
                          avg=dict(hits=agg("hits"), falls=agg("falls"), finish=agg("finish"), score=agg("score"), races=len(runs), race_hits=[r["hits"] for r in runs], race_finish=[round(r["finish"], 1) for r in runs])))
        print(f"{c['brand']:10s} {m['cams']} camera(s) at {m['cam_hz']:.0f} images/s, {m['det']['p50']:5.1f} ms per image | "
              f"{N_BALLS - lanes[-1]['avg']['hits']:.2f} balls avoided out of {N_BALLS} on average over {NS} races")
    lanes.sort(key=lambda l: (-l["cams"], l["avg"]["hits"]))   # replay order: the standings, cameras then balls avoided
    meta = dict(rec_seed=REC, races=NS, record_hz=25, frame=dict(qpos=19, balls=NB), throws=[dict(t=t, dir=d) for t, d in throws(REC)], hit_penalty=HIT_PENALTY,
                rules=dict(throw_from_m=THROW_D, throw_speed=THROW_V, ball_kg=BALL_M, ball_r=BALL_R, fov_deg=round(np.degrees(FOV)), range_m=RANGE, cam_hz=CAM_HZ), lanes=lanes)
    (out / "race.json").write_text(json.dumps(meta, separators=(",", ":")))
    (out / "races.json").write_text(json.dumps(dict(races=NS, rec_seed=REC, chips=races), indent=1))
