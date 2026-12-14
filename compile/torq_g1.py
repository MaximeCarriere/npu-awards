"""Quantise (Synaptics' quantiser, per-tensor) and compile the packed G1 walking step for the Torq NPU (SL2610).
    python torq_g1.py WORKDIR        # in the Torq compiler's Python (torq-compile 2.3.0); writes WORKDIR/g1.vmfb"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]); sys.path.insert(0, str(Path(__file__).resolve().parent))
from torqcompile import vendor_quantize, first_error
q = W / "g1_q.onnx"; vendor_quantize(W / "g1_2d.onnx", q, np.load(W / "calib_g1.npy").reshape(-1, 175))
ml = W / "g1.mlir"
r = subprocess.run([sys.executable, "-m", "iree.compiler.tools.import_onnx", str(q), "-o", str(ml), "--data-prop"], capture_output=True, text=True)
if r.returncode: print("TORQG1 import fail", first_error(r.stdout + r.stderr)); sys.exit()
t = time.time()
r = subprocess.run([str(Path(sys.executable).parent / "torq-compile"), str(ml), "--torq-hw=SL2610", "-o", str(W / "g1.vmfb")], capture_output=True, text=True)
(W / "g1_compile.log").write_text(r.stdout + r.stderr)
print("TORQG1 " + json.dumps({"ok": r.returncode == 0, "s": round(time.time() - t, 1), "error": None if r.returncode == 0 else first_error(r.stdout + r.stderr)[:300]}))
