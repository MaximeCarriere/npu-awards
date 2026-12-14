"""Unitree G1 (12 leg joints) walking in MuJoCo with its released policy, headless.

A port of unitree_rl_gym's deploy/deploy_mujoco/deploy_mujoco.py (BSD-3) with the g1.yaml settings:
physics and PD at 500 Hz, policy at 50 Hz. One addition: the policy's
answer reaches the motors `delay` ms after the observation it was computed from; until then the
previous target is held.

The policy runs from g1_step.onnx (one step; the LSTM memory is passed in and out), or from any
callable step(obs, h, c) -> (action, h, c), e.g. an NPU's recorded answers.
"""
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
DESC = HERE.parent / "third_party/unitree_rl_gym/resources/robots/g1_description"   # scripts/fetch_unitree.sh
XML = DESC / "scene.xml"
KP = np.array([100, 100, 100, 150, 40, 40] * 2, np.float32)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, np.float32)
DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2, np.float32)
ANG_VEL, DOF_POS, DOF_VEL, ACT = 0.25, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25], np.float32)
DT, DEC = 0.002, 10            # 500 Hz physics, policy every 10 steps (50 Hz)


def gravity(q):
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], np.float32)


def onnx_step(path=HERE / "g1_step.onnx"):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def step(obs, h, c):
        a, h, c = s.run(None, {"obs": obs[None], "h": h, "c": c})
        return a[0], h, c
    return step


class G1:
    def __init__(self, step=None):
        self.m = mujoco.MjModel.from_xml_path(str(XML))
        self.m.opt.timestep = DT
        self.d = mujoco.MjData(self.m)
        self.step_fn = step or onnx_step()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d); mujoco.mj_forward(self.m, self.d)
        self.action = np.zeros(12, np.float32); self.target = DEFAULT.copy()
        self.h = np.zeros((1, 64), np.float32); self.c = np.zeros((1, 64), np.float32)
        self.counter = 0; self.pending = []; self.log = []

    def obs(self, cmd):
        d = self.d
        phase = (self.counter * DT) % 0.8 / 0.8
        return np.concatenate([d.qvel[3:6] * ANG_VEL, gravity(d.qpos[3:7]), cmd * CMD_SCALE,
                               (d.qpos[7:] - DEFAULT) * DOF_POS, d.qvel[6:] * DOF_VEL, self.action,
                               [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]]).astype(np.float32)

    def control(self, cmd, delay_ms=0.0, record=None):
        """One 20 ms policy period: observe, compute, and step the physics 10 times; the new target
        lands delay_ms later (held back across periods if the delay is longer than 20 ms)."""
        o = self.obs(cmd)
        if record is not None:
            record.append(np.concatenate([o, self.h[0], self.c[0]]))
        a, self.h, self.c = self.step_fn(o, self.h, self.c)
        self.action = np.asarray(a, np.float32)
        t = self.counter * DT
        self.pending.append((t + delay_ms / 1000 - 1e-9, self.action * ACT + DEFAULT))
        for _ in range(DEC):
            while self.pending and self.pending[0][0] <= self.counter * DT:
                self.target = self.pending.pop(0)[1]
            d = self.d
            d.ctrl[:] = (self.target - d.qpos[7:]) * KP - d.qvel[6:] * KD
            mujoco.mj_step(self.m, d)
            self.counter += 1

    def fallen(self):
        return self.d.qpos[2] < 0.45 or gravity(self.d.qpos[3:7])[2] > -0.6   # pelvis low, or tilted over ~53°

    def yaw(self):
        w, x, y, z = self.d.qpos[3:7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def steer(self, vx):
        """The joystick, the same for every robot: forward at vx, turn rate from the heading error as
        in Unitree's training (0.5 x error, at most 1 rad/s), sideways back to the lane's centre line."""
        yaw, y = self.yaw(), float(self.d.qpos[1])
        return np.array([vx, np.clip(-0.5 * y, -0.3, 0.3), np.clip(0.5 * -yaw, -1, 1)], np.float32)

    def run(self, vx, seconds=None, delay=lambda: 0.0, ramp=1.0, record=None, finish=None, trace=None):
        """Run along +x at vx (ramped up over `ramp` s), until `seconds` pass or x reaches `finish`.
        Returns x reached, time, whether it fell, and the finish time if it got there."""
        self.reset()
        n = int((seconds or 300) / (DT * DEC))
        for k in range(n):
            v = vx * min(1.0, k * DT * DEC / ramp) if ramp else vx
            self.control(self.steer(v), delay(), record)
            if trace is not None:
                trace.append(self.d.qpos.copy())
            t = (k + 1) * DT * DEC
            if self.fallen():
                return dict(x=float(self.d.qpos[0]), t=t, fell=True, finish=None)
            if finish and self.d.qpos[0] >= finish:
                return dict(x=float(self.d.qpos[0]), t=t, fell=False, finish=t)
        return dict(x=float(self.d.qpos[0]), t=n * DT * DEC, fell=False, finish=None)


if __name__ == "__main__":
    import sys
    g = G1()
    for vx in [float(v) for v in (sys.argv[1:] or [0.5, 1.0, 1.5, 2.0])]:
        r = g.run(vx, 200, finish=100)
        print(f"cmd {vx:.1f} m/s: {r['x']:.2f} m in {r['t']:.1f} s, y {g.d.qpos[1]:.2f} m{' FELL' if r['fell'] else ''}")
