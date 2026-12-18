"""Dodgeball sprint: a Unitree G1 (its released walking AI) runs while 3 kg balls are thrown at it, two at a time.

Each robot's chip sets two things, from measurements on that chip (results/timings):
- how many cameras it has: one 60 images/s camera for every 60 images a second its accelerator reads with the
  detector (YOLOv8n, 320 x 320), up to six, spread evenly around the body; 60 degrees of view each, 15 m of range;
- how late it learns of a ball: a camera image every 1/60 s, then the detection, after a time drawn from that
  chip's measured times per image.
The walking AI's answers also reach the motors after that chip's measured delay for one walking step.

A ball seen in time is dodged (brake for a ball from the side, sidestep for one from ahead or behind); a ball
not seen hits, as a real collision in MuJoCo, and may knock the robot over (2 s on the ground, then it stands
up where it fell). Every robot faces the same throws: same times, directions and speeds, aimed at where it
will be. Recorded at 25 Hz for the page to replay.

The defaults are the published race: 10 balls, two at a time, a pair every 1.2 to 1.8 s.
    python dodge.py CAMS:DET_MS ...     # a quick try without boards, e.g. python dodge.py 1:10 6:10
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE.parents[1] / "robot"))
from g1sim import ACT, ANG_VEL, CMD_SCALE, DEC, DEFAULT, DESC, DOF_POS, DOF_VEL, DT, KD, KP, gravity, onnx_step  # noqa: E402
NB = 6                                   # balls in the pool
BALL_R, BALL_M = 0.12, 3.0               # a 3 kg medicine ball
FOV, RANGE, CAM_HZ = math.radians(60), 15.0, 60.0      # each camera: 60 degrees, 15 m, 60 frames/s at most
THROW_D, THROW_V = 7.0, 5.5              # thrown from 7 m at 5.5 m/s (about 1.3 s in the air)
HIT_PENALTY = 5.0                        # seconds added per hit
RUN_V, FINISH = 1.2, 100.0
import os
N_BALLS = int(os.environ.get("BALLS", "10")) or None  # 10 balls per robot, the race ends after the last; BALLS=0: a 100 m run


def scene() -> Path:
    balls = "\n".join(f'<body name="ball{i}" pos="{-50 - 2 * i} -50 {BALL_R}"><freejoint/>'
                      f'<geom name="ball{i}" type="sphere" size="{BALL_R}" mass="{BALL_M}" rgba="0.9 0.3 0.2 1" condim="3" friction="0.6"/></body>'
                      for i in range(NB))
    xml = f"""<mujoco model="g1 dodgeball">
  <include file="g1_12dof.xml"/>
  <worldbody>
    <light pos="1 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.8 0.85 0.85 1"/>
    {balls}
  </worldbody>
</mujoco>"""
    p = DESC / "dodge_scene.xml"
    if not p.exists() or p.read_text() != xml:          # written once, atomically (parallel races share it)
        tmp = p.with_suffix(f".{__import__('os').getpid()}.tmp"); tmp.write_text(xml); tmp.replace(p)
    return p


GAP = tuple(float(v) for v in os.environ.get("GAP", "1.2,1.8").split(","))   # seconds between throws
VOLLEY = int(os.environ.get("VOLLEY", "2"))                                    # balls thrown together


def throws(seed=7, until=200.0):
    """The same throws for every robot: (time, direction from the robot in radians, absolute). A volley: VOLLEY
    balls at once, from different directions."""
    r = np.random.default_rng(seed); t = 3.0; out = []
    while t < until:
        for _ in range(VOLLEY):
            out.append((t, float(r.uniform(-math.pi, math.pi))))
        t += float(r.uniform(*GAP))
    return out


class Race:
    def __init__(self, n_cams: int, det_ms, walk_ms, seed=7, step=None, cam_hz=CAM_HZ):
        self.m = mujoco.MjModel.from_xml_path(str(scene())); self.m.opt.timestep = DT
        self.d = mujoco.MjData(self.m)
        self.n_cams, self.det_ms, self.walk_ms, self.cam_hz = n_cams, np.asarray(det_ms, float), np.asarray(walk_ms, float), cam_hz
        self.rng = np.random.default_rng(seed + 1000 * n_cams)
        self.step_fn = step or onnx_step()
        self.throws = throws(seed)
        bid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.ball_body = [bid(f"ball{i}") for i in range(NB)]
        self.ball_geom = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"ball{i}") for i in range(NB)]
        self.ball_q = [self.m.jnt_qposadr[self.m.body_jntadr[b]] for b in self.ball_body]
        self.ball_v = [self.m.jnt_dofadr[self.m.body_jntadr[b]] for b in self.ball_body]
        robot = bid("pelvis")
        self.robot_geoms = {g for g in range(self.m.ngeom) if self._root(self.m.geom_bodyid[g]) == robot}

    def _root(self, b):
        while self.m.body_parentid[b] != 0:
            b = self.m.body_parentid[b]
        return b

    # ---------------------------------------------------------------- robot
    def stand(self, x=0.0):
        d = self.d; d.qpos[:7] = [x, 0, 0.8, 1, 0, 0, 0]; d.qpos[7:19] = DEFAULT; d.qvel[:18] = 0
        self.action = np.zeros(12, np.float32); self.target = DEFAULT.copy()
        self.h = np.zeros((1, 64), np.float32); self.c = np.zeros((1, 64), np.float32); self.pending = []
        self.phase0 = self.t

    def yaw(self):
        w, x, y, z = self.d.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def obs(self, cmd):
        d = self.d; ph = ((self.t - self.phase0) % 0.8) / 0.8
        return np.concatenate([d.qvel[3:6] * ANG_VEL, gravity(d.qpos[3:7]), cmd * CMD_SCALE, (d.qpos[7:19] - DEFAULT) * DOF_POS,
                               d.qvel[6:18] * DOF_VEL, self.action, [math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)]]).astype(np.float32)

    def fallen(self):
        return self.d.qpos[2] < 0.45 or gravity(self.d.qpos[3:7])[2] > -0.6

    # ---------------------------------------------------------------- balls
    def throw(self, i, direction):
        """Ball i from THROW_D m away in `direction`, aimed at where the robot will be when it arrives (its
        speed along the track kept), at chest height."""
        d = self.d; p = d.qpos[:3].copy(); v = d.qvel[:3].copy(); v[2] = 0
        src = p + THROW_D * np.array([math.cos(direction), math.sin(direction), 0]); src[2] = 1.3
        T = THROW_D / THROW_V
        for _ in range(3):
            aim = p + v * T; aim[2] = 0.95
            T = float(np.linalg.norm((aim - src)[:2])) / THROW_V
        vel = (aim - src) / T; vel[2] = (aim[2] - src[2] + 0.5 * 9.81 * T * T) / T
        q, w = self.ball_q[i], self.ball_v[i]
        d.qpos[q:q + 7] = [*src, 1, 0, 0, 0]; d.qvel[w:w + 6] = [*vel, 0, 0, 0]
        self.balls[i] = dict(t0=self.t, arrive=self.t + T, seen=None, known=None, hit=False, dir=direction, aim=aim[:2].copy())

    def park(self, i):
        q, w = self.ball_q[i], self.ball_v[i]
        self.d.qpos[q:q + 7] = [-50 - 2 * i, -50, BALL_R, 1, 0, 0, 0]; self.d.qvel[w:w + 6] = 0; self.balls[i] = None

    def look(self):
        """One camera frame (all cameras at once): each ball in a camera's view and range is detected; the
        robot knows of it after this chip's detection time."""
        p = self.d.qpos[:3]; yaw = self.yaw()
        for b, i in ((b, i) for i, b in enumerate(self.balls) if b and b["seen"] is None):
            q = self.d.qpos[self.ball_q[i]:self.ball_q[i] + 3]
            rel = q[:2] - p[:2]; dist = float(np.hypot(*rel))
            if dist > RANGE:
                continue
            bear = math.atan2(rel[1], rel[0]) - yaw
            if self.n_cams == 0:
                continue
            cams = [2 * math.pi * k / self.n_cams for k in range(self.n_cams)]
            if any(abs((bear - c + math.pi) % (2 * math.pi) - math.pi) <= FOV / 2 for c in cams):
                b["seen"] = self.t; b["known"] = self.t + float(self.rng.choice(self.det_ms)) / 1000
                self.events.append(dict(t=round(self.t, 3), kind="seen", ball=i, known=round(b["known"], 3)))

    def plan(self):
        """The joystick: run at RUN_V on the lane's centre line, unless a known ball is coming. Then the dodge
        that moves the robot off the ball's aim the most: brake for a ball from the side (the aim was where
        the robot would be at full speed), sidestep for one along the track."""
        yaw, y = self.yaw(), float(self.d.qpos[1]); vx, vy = RUN_V, float(np.clip(-0.5 * y, -0.3, 0.3))
        self.dodging = None
        for b in self.balls:
            if b and b["known"] is not None and self.t >= b["known"] and self.t < b["arrive"] + 0.3 and not b["hit"]:
                along = abs(math.cos(b["dir"]))
                if along < 0.7:
                    vx = 0.0; self.dodging = "brake"
                else:
                    vy = 1.0 if (b["aim"][1] - self.d.qpos[1]) <= 0 else -1.0; self.dodging = "side"
        if self.down_until:
            vx = vy = 0.0
        return np.array([vx, vy, float(np.clip(-0.5 * yaw, -1, 1))], np.float32)

    # ---------------------------------------------------------------- race
    def run(self, record_hz=25, max_s=240.0):
        self.t = 0.0; self.balls = [None] * NB; self.down_until = 0.0
        mujoco.mj_resetData(self.m, self.d)
        for i in range(NB):
            self.park(i)
        self.stand(0.0); mujoco.mj_forward(self.m, self.d)
        hits, falls, seen, unseen, finish = 0, 0, 0, 0, None
        throws = list(self.throws)[:N_BALLS] if N_BALLS else list(self.throws); frames = []; events = self.events = []
        next_frame, next_rec, k = 0.0, 0.0, 0
        while self.t < max_s:
            # throws
            while throws and throws[0][0] <= self.t:
                free = next((i for i, b in enumerate(self.balls) if b is None), None)
                if N_BALLS and (free is None or self.down_until):
                    break                                   # a fixed number of balls: wait until it can be thrown
                _, direction = throws.pop(0)
                if free is not None and not self.down_until:
                    self.throw(free, direction)
                    events.append(dict(t=round(self.t, 3), kind="throw", ball=free, dir=round(direction, 3)))
            if self.t >= next_frame - 1e-9:
                self.look(); next_frame += 1 / self.cam_hz
            # the walking AI, 50 Hz, its answer after this chip's delay
            if k % DEC == 0:
                cmd = self.plan()
                if not self.down_until:
                    a, self.h, self.c = self.step_fn(self.obs(cmd), self.h, self.c)
                    self.action = np.asarray(a, np.float32)
                    self.pending.append((self.t + float(self.rng.choice(self.walk_ms)) / 1000, self.action * ACT + DEFAULT))
            while self.pending and self.pending[0][0] <= self.t:
                self.target = self.pending.pop(0)[1]
            d = self.d
            if self.down_until:
                d.ctrl[:] = -d.qvel[6:18] * KD                # limp on the ground
            else:
                d.ctrl[:] = (self.target - d.qpos[7:19]) * KP - d.qvel[6:18] * KD
            mujoco.mj_step(self.m, d); self.t += DT; k += 1
            # hits: a ball touching the robot
            for c in d.contact[:d.ncon]:
                for i, g in enumerate(self.ball_geom):
                    b = self.balls[i]
                    if b and not b["hit"] and self.t < b["arrive"] + 0.25 and ((c.geom1 == g and c.geom2 in self.robot_geoms) or (c.geom2 == g and c.geom1 in self.robot_geoms)):
                        b["hit"] = True; hits += 1; events.append(dict(t=round(self.t, 3), kind="hit", ball=i, seen=b["seen"] is not None))
            for i, b in enumerate(self.balls):
                if b and self.t > b["arrive"] + 1.5:
                    if b["seen"] is not None: seen += 1
                    else: unseen += 1
                    if not b["hit"]: events.append(dict(t=round(self.t - 1.4, 3), kind="dodged" if b["seen"] is not None else "missed", ball=i))
                    self.park(i)
            # falls: 2 s down, then up where it fell
            if not self.down_until and self.fallen():
                falls += 1; self.down_until = self.t + 2.0; events.append(dict(t=round(self.t, 3), kind="fall"))
            if self.down_until and self.t >= self.down_until:
                self.down_until = 0.0; self.stand(float(d.qpos[0])); events.append(dict(t=round(self.t, 3), kind="up"))
            if self.t >= next_rec - 1e-9:
                frames.append(np.concatenate([d.qpos[:19], *[d.qpos[q:q + 3] for q in self.ball_q]]).astype(np.float32))
                next_rec += 1 / record_hz
            if N_BALLS and not throws and all(b is None for b in self.balls) and finish is None:
                finish = self.t; events.append(dict(t=round(self.t, 3), kind="finish")); break
            if not N_BALLS and finish is None and d.qpos[0] >= FINISH:
                finish = self.t; events.append(dict(t=round(self.t, 3), kind="finish")); break
        return dict(finish=finish, score=None if finish is None else finish + HIT_PENALTY * hits, hits=hits, falls=falls, balls_seen=seen, balls_unseen=unseen, frames=np.stack(frames), events=events)


if __name__ == "__main__":
    import sys, time
    for n, det in [(int(a.split(":")[0]), float(a.split(":")[1])) for a in (sys.argv[1:] or ["1:10", "6:10"])]:
        t = time.time(); r = Race(n, [det], [1.5]).run()
        print(f"{n} camera(s), {det:.0f} ms per image: {N_BALLS - r['hits']} of {N_BALLS} balls avoided, {r['falls']} fall(s), "
              f"{r['balls_seen']} seen, {r['balls_unseen']} never seen ({time.time() - t:.0f} s)")
