"""A chip in the loop: each walking step is computed on the board's accelerator, over ssh.

    step = Chip("hailo")      # a callable step(obs, h, c) -> (action, h, c), for g1sim.G1 and the events

The boards are listed in boards.json at the repository's root (copy boards.example.json): for each chip id,
the ssh host and the command that starts board/serve.py on it. The board reads z[175] float32 on stdin
(the 47 observations, then the memory h and c) and writes y[140] float32 back (12 actions, then h' and c').
"""
import json
import subprocess
from pathlib import Path

import numpy as np

BOARDS = Path(__file__).resolve().parent.parent / "boards.json"


class Chip:
    def __init__(self, cid):
        if not BOARDS.exists():
            raise SystemExit(f"no {BOARDS.name}: copy boards.example.json to boards.json and fill in your boards")
        b = json.loads(BOARDS.read_text())[cid]
        self.p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", b["host"], b["command"]], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        hdr = self._read(4)
        if hdr != b"RDY!":
            raise RuntimeError(f"{cid}: no answer from the board ({hdr!r})")

    def _read(self, n):
        b = b""
        while len(b) < n:
            c = self.p.stdout.read(n - len(b))
            if not c:
                return b
            b += c
        return b

    def __call__(self, obs, h, c):
        z = np.concatenate([obs, h.reshape(-1), c.reshape(-1)]).astype(np.float32)
        self.p.stdin.write(z.tobytes())
        y = np.frombuffer(self._read(140 * 4), np.float32)
        return y[:12].copy(), y[12:76][None].copy(), y[76:140][None].copy()

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=20)
