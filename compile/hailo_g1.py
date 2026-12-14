"""Compile the packed G1 walking step (g1_2d.onnx, z[1,175] -> y[1,140]) for the Hailo-8L with the
Dataflow Compiler: parse, optimise (INT8, calibrated on 512 recorded walking inputs), compile.
    python hailo_g1.py WORKDIR      # in the Dataflow Compiler's Python; writes WORKDIR/g1.hef
For a Hailo-8 (not 8L), change hw_arch to "hailo8"."""
import json, sys, time
from pathlib import Path
import numpy as np
W = Path(sys.argv[1])
from hailo_sdk_client import ClientRunner
t = time.time(); res = {}
try:
    r = ClientRunner(hw_arch="hailo8l")
    r.translate_onnx_model(str(W / "g1_2d.onnx"), "g1")
    cal = np.load(W / "calib_g1.npy").astype(np.float32).reshape(-1, 175)
    r.optimize(cal)
    (W / "g1.hef").write_bytes(r.compile()); res.update(ok=True)
except BaseException as e:
    res.update(ok=False, error=(type(e).__name__ + ": " + str(e))[:600])
res["s"] = round(time.time() - t, 1); print("HAILOG1 " + json.dumps(res), flush=True)
