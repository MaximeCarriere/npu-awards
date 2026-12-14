"""Compile one ONNX file for the Synaptics Torq NPU (Coralboard SL, SL2610). torq_g1.py uses its helpers.

Runs in the Torq compiler's own Python (torq-compiler 2.3.0, Python 3.12):

    python torqcompile.py JOB.json

JOB.json: {"onnx", "out", "hw" (SL2610), "vendor_quant" (bool), "calib" (.npy, the calibration inputs;
with vendor_quant), "mem_gb"}.
Prints one line "TORQCOMPILE {json}": ok, the .vmfb, its size, compile seconds, the error.

- vendor_quant: the FP32 file is quantised first with Synaptics' own wrapper of ONNX
  Runtime's static quantiser (torq.lab onnx_static_quantize), per-tensor (per-channel
  weights crash torq-compile 2.2.1 and 2.3.0), on the calibration inputs: the vendor
  toolchain alone, at its standard settings.
- the compile is capped in memory (large models can take over 20 GB).
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _cap(gb: float):
    def f():
        lim = int(gb * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    return f


def vendor_quantize(src: Path, dst: Path, calib: np.ndarray) -> None:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader
    from torq.lab.quantization.onnx.static._quantization import onnx_static_quantize
    m = onnx.load(str(src))
    name = m.graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(calib):
                return None
            self.i += 1
            return {name: np.ascontiguousarray(calib[self.i - 1:self.i], np.float32)}

    onnx.save(onnx_static_quantize(m, calibration_data_reader=Reader(), per_channel=False), str(dst))


def first_error(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    hits = [l for l in lines if "error" in l.lower() or "Assertion" in l or "Segmentation" in l]
    return ((hits or lines or ["no output"])[0])[:500]


def main(job_file: str) -> None:
    job = json.loads(Path(job_file).read_text())
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    src = Path(job["onnx"])
    res = {"hw": job.get("hw", "SL2610"), "vendor_quant": bool(job.get("vendor_quant"))}
    bindir = Path(sys.executable).parent
    t = time.time()
    try:
        if job.get("vendor_quant"):
            q = out / "model_vq.onnx"
            vendor_quantize(src, q, np.load(job["calib"]))
            src = q
            res["quantised_s"] = round(time.time() - t, 1)
        mlir = out / "model.mlir"
        r = subprocess.run([sys.executable, "-m", "iree.compiler.tools.import_onnx", str(src), "-o", str(mlir),
                            "--data-prop"], capture_output=True, text=True, timeout=1800)
        if r.returncode or not mlir.is_file():
            res.update(ok=False, stage="import", error=first_error(r.stdout + r.stderr))
        else:
            vmfb = out / "model.vmfb"
            r = subprocess.run([str(bindir / "torq-compile"), str(mlir), f"--torq-hw={res['hw']}", "-o", str(vmfb)],
                               capture_output=True, text=True, timeout=float(job.get("timeout_s", 3000)),
                               preexec_fn=_cap(float(job.get("mem_gb", 24))))
            (out / "compile.log").write_text(r.stdout + r.stderr)
            if r.returncode == 0 and vmfb.is_file():
                res.update(ok=True, stage="compile", vmfb=str(vmfb), vmfb_mb=vmfb.stat().st_size / 2 ** 20)
            else:
                why = first_error(r.stdout + r.stderr)
                if r.returncode < 0:
                    why = f"killed by signal {-r.returncode} ({'memory cap' if -r.returncode in (6, 9, 11) else 'signal'}): " + why
                res.update(ok=False, stage="compile", returncode=r.returncode, error=why)
        mlir.unlink(missing_ok=True)
    except subprocess.TimeoutExpired as e:
        res.update(ok=False, error=f"took longer than {e.timeout:.0f} s")
    except BaseException as e:                                   # a refusal is a result
        res.update(ok=False, error=(type(e).__name__ + ": " + str(e)).strip()[:600])
    res["compile_s"] = round(time.time() - t, 1)
    (out / "model_vq.onnx").unlink(missing_ok=True)
    print("TORQCOMPILE " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
