"""Balance beam: a Unitree G1 (its released walking AI) walks a beam that narrows, over a pit.

Every walking step is computed on the chip itself (robot/chip.py: the board's accelerator in the loop, over ssh);
the simulation waits for each answer, so only the chip's numbers matter here, not its speed. The beam is
planks 0.5 m long, each narrower than the last; a foot that lands past the edge finds nothing under it and the
robot falls into the pit. The joystick is the same for every robot (g1sim.G1.steer: straight on, back to the
centre line). Recorded at 25 Hz for the page to replay.

    python beam.py CHIP OUT.json [YAW_DEG] [WIND_N]     # CHIP: an id from boards.json, or fp32 (no board)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "robot"))
from g1sim import DEC, DESC, DT, G1, gravity, onnx_step  # noqa: E402
PLANK, N_PLANKS = 0.5, 40                      # 20 m of beam
W0, W1 = 0.70, 0.20                            # width at the start and at the end (m)
START = 1.5                                    # first planks full width: room to get going
PIT = -1.2                                     # pit floor, below the beam's top
VX, SECONDS = 0.6, 45.0
GUST_S = 1.6                                   # one gust: rises and falls over 1.6 s


def wind(strength, seed=3, until=SECONDS):
    """Sideways gusts, the same for every robot: every 2 to 3.5 s a gust from the left or the right, its peak
    between 60 and 100 % of `strength` (newtons on the robot's body), rising and falling smoothly.
    Returns the force (N, +y = towards the robot's left) at each 20 ms control period."""
    n = int(until / (DT * DEC)); f = np.zeros(n, np.float32)
    if not strength:
        return f
    r = np.random.default_rng(seed); t = 2.0
    while t < until:
        peak = strength * r.uniform(0.6, 1.0) * r.choice([-1.0, 1.0])
        k0, k1 = int(t / (DT * DEC)), int((t + GUST_S) / (DT * DEC))
        u = np.linspace(0, 1, max(1, k1 - k0), endpoint=False)
        f[k0:k1] += (peak * 0.5 * (1 - np.cos(2 * np.pi * u)))[: len(f[k0:k1])]
        t += r.uniform(2.0, 3.5)
    return f


def widths():
    out = []
    for i in range(N_PLANKS):
        x0 = i * PLANK - 0.5
        f = min(1.0, max(0.0, (x0 - START) / (N_PLANKS * PLANK - 0.5 - START - PLANK)))
        out.append(round(W0 + (W1 - W0) * f, 3))
    return out


def scene() -> Path:
    planks = "\n".join(
        f'<geom name="plank{i}" type="box" pos="{i * PLANK - 0.5 + PLANK / 2:.3f} 0 -0.1" size="{PLANK / 2 - 0.002:.3f} {w / 2:.3f} 0.1" '
        f'rgba="0.8 0.6 0.4 1" friction="1 0.005 0.0001"/>' for i, w in enumerate(widths()))
    xml = f"""<mujoco model="g1 beam">
  <include file="g1_12dof.xml"/>
  <worldbody>
    <light pos="1 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="pit" size="0 0 0.05" type="plane" pos="0 0 {PIT}" rgba="0.3 0.5 0.6 1"/>
    {planks}
  </worldbody>
</mujoco>"""
    p = DESC / "beam_scene.xml"
    if not p.exists() or p.read_text() != xml:
        tmp = p.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(xml); tmp.replace(p)
    return p


class Beam(G1):
    def __init__(self, step=None):
        self.m = mujoco.MjModel.from_xml_path(str(scene())); self.m.opt.timestep = DT
        self.d = mujoco.MjData(self.m)
        self.step_fn = step or onnx_step()
        self.ref = onnx_step(); self.err = []          # the float model on the same observations: how far the chip's answers are
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]

    def off(self):
        """On the beam: pelvis above it and upright; off: dropped below the beam's top or tipped over."""
        return self.d.qpos[2] < 0.45 or gravity(self.d.qpos[3:7])[2] > -0.6

    def walk(self, yaw_deg=0.0, wind_n=0.0):
        self.reset()
        gusts = wind(wind_n); pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        a = np.radians(yaw_deg) / 2                     # the start heading, turned a little: one race per trial
        self.d.qpos[3:7] = [np.cos(a), 0, 0, np.sin(a)]; mujoco.mj_forward(self.m, self.d)
        n = int(SECONDS / (DT * DEC)); frames, steps, fell_at, events = [], [], None, []
        on = [False, False]
        for k in range(n):
            cmd = self.steer(VX * min(1.0, k * DT * DEC / 1.0))
            o, h, c = self.obs(cmd), self.h.copy(), self.c.copy()
            self.d.xfrc_applied[pelvis, 1] = gusts[k] if k < len(gusts) else 0.0   # the wind pushes the body sideways
            self.control(cmd, 0.0)
            if fell_at is None:                         # float answer to the same observation and the chip's own memory
                r, _, _ = self.ref(o, h, c)
                self.err.append(float(np.abs(self.action - r).mean() / (np.abs(r).mean() + 1e-9)))
            t = (k + 1) * DT * DEC
            for j, f in enumerate(self.feet):           # footprints: where each foot comes down
                p = self.d.xpos[f]; down = p[2] < 0.06
                if down and not on[j]:
                    steps.append([round(t, 2), j, round(float(p[0]), 3), round(float(p[1]), 3)])
                on[j] = down
            if k % 2 == 1:
                frames.append(self.d.qpos[:19].astype(np.float32).copy())
            if fell_at is None and self.off():
                fell_at = (t, float(self.d.qpos[0])); events.append(dict(t=round(t, 2), kind="fall", x=round(fell_at[1], 2)))
            if fell_at and t > fell_at[0] + 2.5:        # 2.5 s more to watch the fall, then stop
                break
            if fell_at is None and self.d.qpos[0] >= N_PLANKS * PLANK - 0.5 - 0.3:
                events.append(dict(t=round(t, 2), kind="finish", x=round(float(self.d.qpos[0]), 2)))
                for _ in range(25):
                    self.control(self.steer(0.0), 0.0); frames.append(self.d.qpos[:19].astype(np.float32).copy())
                break
        return dict(frames=np.stack(frames), steps=steps, events=events,
                    distance=round(fell_at[1] if fell_at else float(self.d.qpos[0]), 2),
                    fell=fell_at is not None, drift=round(float(np.mean(self.err)), 4), t=round(fell_at[0] if fell_at else t, 2))


if __name__ == "__main__":
    cid, out = sys.argv[1], Path(sys.argv[2]); yaw = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    wind_n = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    if cid == "fp32":
        step = None
    else:
        from chip import Chip
        step = Chip(cid)
    r = Beam(step).walk(yaw, wind_n)
    np.save(out.with_suffix(".frames.npy"), r.pop("frames"))
    out.write_text(json.dumps(dict(chip=cid, yaw_deg=yaw, wind_n=wind_n, **r)))
    print(cid, r["distance"], "m", "FELL" if r["fell"] else "finished", r["t"], "s")
    if step is not None:
        step.close()
