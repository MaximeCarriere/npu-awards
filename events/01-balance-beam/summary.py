"""The event's results from results/walks, no board needed: distance per chip (mean ± sample std of the three starts),
per wind level, and each chip's error per step against the float model.
    python summary.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CHIPS = [("jetson", "NVIDIA Jetson Orin Nano", "FP16"), ("qcs", "Qualcomm QCS8300", "FP16"), ("rk", "Rockchip RK3588", "FP16"),
         ("hailo", "Hailo-8L", "INT8"), ("deepx", "DeepX DX-M1", "INT8"), ("coral", "Synaptics SL2610", "INT8")]
WINDS = [0, 3, 6, 9]

print(f"{'chip':26s} {'':5s}" + "".join(f"{f'wind {w} N':>15s}" for w in WINDS) + f"{'error/step':>12s}")
for cid, name, bits in CHIPS:
    row, err = [], None
    for w in WINDS:
        rs = [json.loads((HERE / f"results/walks/{cid}_{y}_w{w}.json").read_text()) for y in ("+0", "-1", "+1")]
        d = np.array([r["distance"] for r in rs])
        row.append(f"{d.mean():6.1f} ± {d.std(ddof=1):3.1f} m")
        if w == 0:
            err = np.mean([r["drift"] for r in rs])
    print(f"{name:26s} {bits:5s}" + "".join(f"{c:>15s}" for c in row) + f"{err * 100:11.1f}%")
