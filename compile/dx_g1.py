"""Compile the Unitree G1 walking step (robot/g1_packed.onnx, copied to WORKDIR as g1_2d.onnx) for the DeepX DX-M1
with DX-COM, INT8, calibrated on 512 recorded walking inputs (WORKDIR/calib_g1.npy):

    python dx_g1.py WORKDIR          # in the Python that has DX-COM's dx_com; writes WORKDIR/build_g1/*.dxnn

The inputs are the robot's float observations, fed as they are: no 0-255 pixels, no normalisation in front.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
import dx_com  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

for name in ("g1",):
    x = np.load(work / f"calib_{name}.npy").astype(np.float32)     # N, 1, n
    cal = [torch.from_numpy(x[i]) for i in range(len(x))]

    class Cal(Dataset):
        def __len__(self):
            return len(cal)

        def __getitem__(self, i):
            return cal[i]

    out = work / f"build_{name}"
    out.mkdir(exist_ok=True)
    t = time.time()
    res = {"model": name}
    try:
        dx_com.compile(model=str(work / f"{name}_2d.onnx"), output_dir=str(out),
                       dataloader=DataLoader(Cal(), batch_size=1, collate_fn=lambda b: b[0]),
                       calibration_method="ema", calibration_num=len(cal), gen_log=True)
        dx = sorted(out.glob("*.dxnn"))
        res.update(ok=bool(dx), dxnn=str(dx[0]) if dx else None)
    except BaseException as e:
        res.update(ok=False, error=(type(e).__name__ + ": " + str(e))[:800])
    res["compile_s"] = round(time.time() - t, 1)
    log = out / "compiler.log"
    if log.is_file():
        import re
        g = re.search(r"Final result: (\d+) NPU groups, (\d+) CPU groups", log.read_text(errors="replace"))
        if g:
            res.update(npu_groups=int(g.group(1)), cpu_groups=int(g.group(2)))
    print("DXG1 " + json.dumps(res), flush=True)
