"""The event's results from results/, no board needed: round 1 (one camera each), round 2 (as many cameras as the
chip can read; the medals), the speed check (balls from the front, faster and faster) and the joint check (the
detector and the walking AI at once, on two boards).
    python summary.py
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
NAMES = {"Rockchip": "Rockchip RK3588", "NVIDIA": "NVIDIA Jetson Orin Nano", "Qualcomm": "Qualcomm QCS8300",
         "DeepX": "DeepX DX-M1", "Hailo": "Hailo-8L", "Synaptics": "Synaptics SL2610"}
ms = lambda v: f"{st.mean(v):.2f} ± {st.stdev(v):.1f}"

r1 = json.loads((R / "round1.json").read_text())["chips"]
print("Round 1, one camera each: balls avoided out of 10 (mean ± std of 20 races)")
for b, v in sorted(r1.items(), key=lambda kv: -st.mean(kv[1]["avoided"])):
    print(f"  {NAMES[b]:25s} {v['det_p50_ms']:5.1f} ms per image   {ms(v['avoided'])}")

r2 = json.loads((R / "round2.json").read_text())["chips"]
print("\nRound 2, as many cameras as the chip can read (the medals)")
rank = sorted(r2.items(), key=lambda kv: (-kv[1]["cams"], -st.mean(kv[1]["avoided"])))
for k, (b, v) in enumerate(rank):
    place = ["gold", "silver", "bronze"][k] if k < 3 else ("5=" if v["cams"] == 1 else "")
    print(f"  {place:6s} {NAMES[b]:25s} {v['cams']} camera{'s' if v['cams'] > 1 else ' '}   {ms(v['avoided'])}   falls in {sum(f > 0 for f in v['falls'])} of 20 races")

sp = json.loads((R / "speed_check.json").read_text())
print(f"\nSpeed check: share of balls dodged, {sp['seeds']} races of {sp['throws']} balls from the front, at each speed (m/s)")
show = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
print(f"  {'':25s} {'':>8s} " + "".join(f"{v:>6g}" for v in show))
for b, v in sorted(sp["chips"].items(), key=lambda kv: kv[1]["det_p50"]):
    print(f"  {NAMES[b]:25s} {r1[b]['det_p50_ms']:5.1f} ms " + "".join(f"{v['dodged'][sp['speeds'].index(s)]:6.0%}" for s in show))

print("\nJoint check: the detector and the walking AI at once (medians; walking AI's slowest step at the race's load)")
for f, name in (("joint-rk.json", "Rockchip RK3588, 6 cameras"), ("joint-syn.json", "Synaptics SL2610, 1 camera")):
    runs = json.loads((R / "joint" / f).read_text())["runs"]
    get = lambda ph, key: st.mean(r[key]["p50"] if isinstance(r[key], dict) else r[key] for r in runs if r["phase"] == ph)
    slow = max(r["g1_ms"]["max"] for r in runs if r["phase"] == "joint_paced")
    print(f"  {name:28s} per image {get('det_paced', 'det_ms'):4.1f} -> {get('joint_paced', 'det_ms'):4.1f} ms, "
          f"flat out {get('det_max', 'fps'):4.0f} -> {get('joint_max', 'fps'):4.0f} images/s, "
          f"walking step {get('g1_alone', 'g1_ms'):3.1f} -> {get('joint_paced', 'g1_ms'):3.1f} ms (slowest {slow:.1f} of 20 ms)")
