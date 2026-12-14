"""Balance beam for the six chips, each in the loop (chip.py), three starts each; writes the page's data.
    python beam_race.py [OUTDIR]      # OUTDIR defaults to replay/data; about 5 minutes: one ssh round trip per step
Walks already in results/walks (with their .frames.npy) are reused; the six chips walk in parallel.
"""
import base64, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from beam import DEC, DT, N_PLANKS, PIT, PLANK, VX, wind, widths

HERE = Path(__file__).resolve().parent
PY = sys.executable
CHIPS = [   # page id, chip-in-the-loop id, brand, accelerator, colour
    dict(id="qcs", chip="qnn", brand="Qualcomm", npu="QCS8300 · Hexagon NPU (FP16)", color="#3253dc"),
    dict(id="deepx", chip="dx", brand="DeepX", npu="DX-M1 NPU card (INT8)", color="#e8590c"),
    dict(id="jetson", chip="trt", brand="NVIDIA", npu="Jetson Orin Nano · GPU (FP16; no NPU)", color="#76b900"),
    dict(id="hailo", chip="hailo", brand="Hailo", npu="Hailo-8L on a Raspberry Pi 5 (INT8)", color="#c51a4a"),
    dict(id="rk", chip="rknn", brand="Rockchip", npu="RK3588 NPU (FP16)", color="#7c3aed"),
    dict(id="coral", chip="torq", brand="Synaptics", npu="Astra SL2610 · Torq NPU (INT8)", color="#0e9aa7"),
]
YAWS = [0.0, -1.0, 1.0]       # trial 1 (the replay) starts straight; 2 and 3 turned by a degree
WINDS = [0.0, 3.0, 6.0, 9.0]  # peak sideways gust, newtons (the same gusts for every robot)


def run(job):
    c, yaw, w, tmp = job
    out = tmp / f"{c['id']}_{yaw:+.0f}_w{w:g}.json"
    if not out.with_suffix(".frames.npy").exists():         # a board takes one client at a time (Hailo: one device handle)
      subprocess.run([PY, str(HERE / "beam.py"), c["chip"], str(out), str(yaw), str(w)], check=True, cwd=HERE, capture_output=True)
    return c["id"], yaw, w, json.loads(out.read_text()), np.load(out.with_suffix(".frames.npy"))


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "replay/data"; out.mkdir(parents=True, exist_ok=True)
    tmp = HERE / "results/walks"; tmp.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(CHIPS)) as ex:      # the chips in parallel, each chip's walks one after another
        res = [r for rs in ex.map(lambda c: [run((c, y, w, tmp)) for w in WINDS for y in YAWS], CHIPS) for r in rs]
    levels = []
    for w in WINDS:
        lanes = []
        for c in CHIPS:
            rs = [(y, r, f) for (i, y, ww, r, f) in res if i == c["id"] and ww == w]
            rec = next((r, f) for (y, r, f) in rs if y == 0.0)
            trials = [dict(yaw=y, distance=r["distance"], fell=r["fell"], t=r["t"], drift=r["drift"]) for (y, r, f) in rs]
            lanes.append(dict(c, race=dict(steps=rec[0]["steps"], events=rec[0]["events"], distance=rec[0]["distance"], fell=rec[0]["fell"],
                                           t=rec[0]["t"], frames=len(rec[1])),
                              trials=trials, avg=dict(distance=round(float(np.mean([t["distance"] for t in trials])), 2),
                                                      drift=round(float(np.mean([t["drift"] for t in trials])), 4))))
            (out / f"lane-{c['id']}-w{w:g}.json").write_text(json.dumps({"f32": base64.b64encode(rec[1].astype(np.float32).tobytes()).decode()}))
            print(f"wind {w:3.0f} N  {c['brand']:10s} " + "  ".join(f"{t['distance']:6.2f} m" for t in trials) + f"   error {lanes[-1]['avg']['drift'] * 100:.1f} %")
        g = wind(w)[1::2]                                # the gusts at the replay's 25 Hz
        levels.append(dict(wind_n=w, gust_n=[round(float(v), 2) for v in g], lanes=lanes))
    (out / "race.json").write_text(json.dumps(dict(record_hz=25, frame=dict(qpos=19), vx=VX,
        beam=dict(plank=PLANK, n=N_PLANKS, x0=-0.5, widths=widths(), pit=PIT), levels=levels)))
