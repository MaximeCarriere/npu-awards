"""The speed check: does answering sooner help? One camera ahead, every ball thrown from the front (within 9
degrees of straight ahead, so every robot sees every ball), one at a time, faster and faster: 3 to 11 m/s.
Each chip with its round-1 time per image. For each chip and speed: the share of balls dodged over 20 races of
6 balls, the same throws for every chip.

    python speed_check.py OUT.json        # 17 speeds x 6 chips x 20 races, a few minutes on 8 cores
"""
import json, math, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ["BALLS"] = "6"                 # 6 single balls a race (read by dodge at import)
os.environ["VOLLEY"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dodge                               # noqa: E402
import dodge_race as D                     # noqa: E402
import round1                              # noqa: E402

NB_THROWS, GAP_S, SPREAD = 6, 2.5, math.radians(9)
SPEEDS = [float(v) for v in os.environ.get("SPEEDS", ",".join(str(3 + 0.5 * i) for i in range(17))).split(",")]
SEEDS = int(os.environ.get("SEEDS", "20"))


def front_throws(seed):
    r = np.random.default_rng(10_000 + seed)
    return [(3.0 + GAP_S * j, float(r.uniform(-SPREAD, SPREAD))) for j in range(NB_THROWS)]


def one(a):
    i, v, seed = a; det, walk, hz, _ = round1.setup(D.CHIPS[i])
    dodge.THROW_V = v
    race = dodge.Race(1, det, walk, seed=seed, cam_hz=hz); race.throws = front_throws(seed)
    return i, v, seed, race.run()["hits"]


if __name__ == "__main__":
    jobs = [(i, v, s) for v in SPEEDS for i in range(len(D.CHIPS)) for s in range(1, SEEDS + 1)]
    with Pool(int(os.environ.get("PROCS", "8"))) as p:
        res = p.map(one, jobs, chunksize=1)
    out = {"speeds": SPEEDS, "seeds": SEEDS, "throws": NB_THROWS, "spread_deg": 9, "chips": {}}
    for i, c in enumerate(D.CHIPS):
        _, _, hz, p50 = round1.setup(c)
        rows = {str(v): [h for (j, vv, s, h) in sorted(res, key=lambda x: x[2]) if j == i and vv == v] for v in SPEEDS}
        out["chips"][c["brand"]] = dict(det_p50=round(p50, 2), cam_hz=round(hz, 1), hits=rows,
                                        dodged=[round(1 - sum(rows[str(v)]) / (SEEDS * NB_THROWS), 3) for v in SPEEDS])
        print(f"{c['brand']:10s} {p50:5.1f} ms  " + " ".join(f"{d:.2f}" for d in out["chips"][c["brand"]]["dodged"]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out))
