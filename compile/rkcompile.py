"""Compile one ONNX file for the Rockchip RK3588 NPU with rknn-toolkit2. rk_g1.py writes the job for the G1.

Runs in the toolkit's own Python (rknn-toolkit2 2.5.0, matching the board's runtime librknnrt 2.5.0):

    python rkcompile.py JOB.json

JOB.json: {"onnx", "calib" (.npy, the normalised calibration inputs N,C,H,W, or N,n for a vector model),
"pre" ({"mean", "std", "scale"}), "quant" (bool: INT8, else FP16), "algorithm" (normal | mmse |
kl_divergence | gdq), "method" (channel | layer), "opt_level" (0-3), "out"; optional "dtype" (w8a8 |
w8a16 | w16a16i_dfp), "auto_hybrid" (bool: the toolkit keeps the layers its INT8 gets wrong in float,
judged by cosine against FP32, threshold "hybrid_cos"), "hybrid_level" (quantized_hybrid_level)}.
A file that is already quantised (QDQ) is compiled with "quant" false: the toolkit reads its scales.
Prints one line "RKCOMPILE {json}" with the .rknn path, its size and the compile seconds.

How (Rockchip's own recipe, checked on ResNet18 2026-11-13: FP16 and INT8 agree with FP32 on
100 % of top-1):
- the normalisation goes in the .rknn (mean_values / std_values in pixel units), so the board
  feeds raw uint8 pixels, NHWC;
- calibration: raw 0-255 pixels, one .npy per image in the model's own layout (N,C,H,W; the
  toolkit refuses NHWC .npy for an NCHW model), listed by absolute path (relative paths are
  read from the list's own folder).
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


def pixels(x: np.ndarray, pre: dict) -> np.ndarray:
    c = x.shape[1]
    scale = float(pre.get("scale") or 1 / 255)
    mean = np.asarray(pre.get("mean") or [0.0] * c, np.float32).reshape(1, -1, 1, 1)
    std = np.asarray(pre.get("std") or [1.0] * c, np.float32).reshape(1, -1, 1, 1)
    return np.clip(np.rint((x * std + mean) / scale), 0, 255)


def main(job_file: str) -> None:
    from rknn.api import RKNN
    job = json.loads(Path(job_file).read_text())
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    pre = job.get("pre") or {}
    calib = np.load(job["calib"])
    c = calib.shape[1]
    scale = float(pre.get("scale") or 1 / 255)
    mean = [float(v) / scale for v in (pre.get("mean") or [0.0] * c)]
    std = [float(v) / scale for v in (pre.get("std") or [1.0] * c)]
    res = {"ok": False, "quant": bool(job.get("quant")), "algorithm": job.get("algorithm"), "method": job.get("method"),
           **{k: job[k] for k in ("dtype", "auto_hybrid", "hybrid_level", "hybrid_cos") if job.get(k)}}
    ds = None
    if job.get("quant"):
        d = out / "calib"
        d.mkdir(exist_ok=True)
        ds = out / "dataset.txt"
        with open(ds, "w") as f:
            for i, x in enumerate(pixels(calib, pre)):
                p = (d / f"{i}.npy").resolve()
                np.save(p, x[None].astype(np.float32))
                f.write(f"{p}\n")
        res["calibration_images"] = len(calib)
    log = io.StringIO()
    t = time.time()
    r = RKNN(verbose=False)
    try:
        with contextlib.redirect_stdout(log):
            extra = {}
            if job.get("hybrid_level"):
                extra["quantized_hybrid_level"] = int(job["hybrid_level"])
            if job.get("hybrid_cos"):
                extra["auto_hybrid_cos_thresh"] = float(job["hybrid_cos"])
            r.config(mean_values=[mean], std_values=[std], target_platform="rk3588",
                     quantized_dtype=job.get("dtype") or "w8a8", quantized_algorithm=job.get("algorithm") or "normal",
                     quantized_method=job.get("method") or "channel",
                     optimization_level=int(job.get("opt_level", 3)), **extra)
            rc = r.load_onnx(model=job["onnx"])
            if rc == 0:
                kw = {"auto_hybrid": True} if job.get("quant") and job.get("auto_hybrid") else {}
                rc = r.build(do_quantization=bool(job.get("quant")), dataset=str(ds) if ds else None, **kw)
            if rc == 0:
                rc = r.export_rknn(str(out / "model.rknn"))
        res["compile_s"] = round(time.time() - t, 1)
        if rc == 0 and (out / "model.rknn").is_file():
            res.update(ok=True, rknn=str(out / "model.rknn"), rknn_mb=(out / "model.rknn").stat().st_size / 2 ** 20)
        else:
            res["error"] = first_error(log.getvalue()) or f"rknn-toolkit2 returned {rc}"
    except Exception as exc:                    # the toolkit raises on what it refuses
        res["compile_s"] = round(time.time() - t, 1)
        res["error"] = first_error(log.getvalue()) or f"{type(exc).__name__}: {exc}"[:400]
    finally:
        r.release()
        for p in (out / "calib").glob("*.npy") if (out / "calib").is_dir() else []:
            p.unlink()
    (out / "build.log").write_text(log.getvalue())
    print("RKCOMPILE " + json.dumps(res), flush=True)


def first_error(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    hits = [l for l in lines if re.match(r"^E\b", l) or "Error" in l or "error" in l]
    return (hits[-1] if hits else "")[:500]


if __name__ == "__main__":
    main(sys.argv[1])
