"""Compile the packed G1 walking step for the Rockchip RK3588 NPU, FP16 (rknn-toolkit2's default build without
quantisation), through rkcompile.py:
    python rk_g1.py WORKDIR          # in rknn-toolkit2's Python; writes WORKDIR/build_rk/model.rknn
"""
import json, sys
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(Path(__file__).resolve().parent))
from rkcompile import main
np.save(W / "calib_g1_2d.npy", np.load(W / "calib_g1.npy").reshape(-1, 175))
job = dict(onnx=str(W / "g1_2d.onnx"), calib=str(W / "calib_g1_2d.npy"),
           pre=dict(scale=1, mean=[0] * 175, std=[1] * 175), quant=False, opt_level=3, out=str(W / "build_rk"))
(W / "job_rk_g1.json").write_text(json.dumps(job))
main(str(W / "job_rk_g1.json"))
