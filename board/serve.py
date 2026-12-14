"""Runs on the board: the walking AI on its accelerator, one step per request.

    python serve.py --placement qnn|trt|dx|torq|rknn|hailo|cpu MODEL [--qnn-lib PATH]

The simulator (on another machine, through robot/chip.py and ssh) sends z[175] float32 on stdin and gets
y[140] float32 back on stdout, one walking step at a time. It prints RDY! once the model is loaded.
Vendor logs go to stderr, never into the answers.

MODEL per placement (see compile/README.md):
    qnn    g1_packed.onnx    Qualcomm, ONNX Runtime with the QNN execution provider, HTP in FP16
    trt    g1_step.onnx      NVIDIA Jetson, TensorRT FP16 (the engine is built on first run, cached next to it)
    rknn   g1.rknn           Rockchip RK3588, rknnlite (FP16 build)
    hailo  g1.hef            Hailo-8 / 8L, HailoRT (INT8 build)
    dx     g1.dxnn           DeepX DX-M1, dx_engine (INT8 build)
    torq   g1.vmfb           Synaptics SL2610, IREE runtime, device "torq" (INT8 build)
    cpu    g1_packed.onnx    any board's CPU, ONNX Runtime FP32: the reference
Only the placement you use needs its runtime installed.
"""
import argparse
import ctypes
import os
import sys
from pathlib import Path

import numpy as np


def ort_runner(model: Path, qnn_lib: str | None):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    o.log_severity_level = 3
    if qnn_lib:
        if "QNNExecutionProvider" not in {d.ep_name for d in ort.get_ep_devices()}:
            ort.register_execution_provider_library("QNNExecutionProvider", qnn_lib)
        devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
        o.add_provider_for_devices(devs, {"enable_htp_fp16_precision": "1", "htp_performance_mode": "burst"})
        s = ort.InferenceSession(str(model), o)
    else:
        s = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return lambda x: s.run(None, {name: x})[0]


def trt_runner(model: Path):
    """TensorRT FP16 engine; copy in, run, copy out, synchronise. g1_step.onnx has three inputs (obs, h, c) and
    three outputs: the packed vector is split across the inputs, and the outputs joined."""
    import tensorrt as trt
    cu = ctypes.CDLL("libcuda.so.1")
    cu.cuInit(0)
    dev, cctx = ctypes.c_int(), ctypes.c_void_p()
    cu.cuDeviceGet(ctypes.byref(dev), 0)
    cu.cuDevicePrimaryCtxRetain(ctypes.byref(cctx), dev)
    cu.cuCtxSetCurrent(cctx)
    log = trt.Logger(trt.Logger.ERROR)
    plan = model.with_suffix(".fp16.plan")
    if not plan.exists():
        b = trt.Builder(log)
        net = b.create_network(0)
        p = trt.OnnxParser(net, log)
        assert p.parse_from_file(str(model)), [str(p.get_error(i)) for i in range(p.num_errors)]
        cfg = b.create_builder_config()
        cfg.set_flag(trt.BuilderFlag.FP16)
        plan.write_bytes(bytes(b.build_serialized_network(net, cfg)))
    eng = trt.Runtime(log).deserialize_cuda_engine(plan.read_bytes())
    ctx = eng.create_execution_context()
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    xins = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outs = [n for n in names if n not in xins]
    host, devp = {}, {}
    for n in names:
        a = np.zeros(tuple(eng.get_tensor_shape(n)), trt.nptype(eng.get_tensor_dtype(n)))
        d = ctypes.c_uint64()
        cu.cuMemAlloc_v2(ctypes.byref(d), ctypes.c_size_t(a.nbytes))
        ctx.set_tensor_address(n, d.value)
        host[n], devp[n] = a, d
    stream = ctypes.c_void_p()
    cu.cuStreamCreate(ctypes.byref(stream), 0)

    def run(x):
        flat, k = np.asarray(x, np.float32).reshape(-1), 0
        for n in xins:
            v = np.ascontiguousarray(flat[k:k + host[n].size].reshape(host[n].shape), dtype=host[n].dtype); k += host[n].size
            cu.cuMemcpyHtoDAsync_v2(devp[n], v.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(v.nbytes), stream)
        ctx.execute_async_v3(stream.value)
        for o in outs:
            cu.cuMemcpyDtoHAsync_v2(host[o].ctypes.data_as(ctypes.c_void_p), devp[o], ctypes.c_size_t(host[o].nbytes), stream)
        cu.cuStreamSynchronize(stream)
        return np.concatenate([host[o].reshape(1, -1).astype(np.float32) for o in outs], axis=1)
    return run


def dx_runner(dxnn: Path):
    """DeepX DX-M1 through dx_engine: copy to the card over PCIe, run on the NPU, copy back."""
    from dx_engine import InferenceEngine
    ie = InferenceEngine(str(dxnn))
    info = ie.get_input_tensors_info()[0]
    dt = np.dtype(info.get("dtype", np.float32))
    shape = [int(d) for d in info.get("shape") or []]
    return lambda x: np.asarray(ie.run(np.ascontiguousarray(np.asarray(x).reshape(shape).astype(dt)))[0])


def torq_runner(vmfb: Path):
    """Synaptics Torq NPU through IREE's runtime (device "torq"): float in, INT8 on the NPU, float out."""
    import iree.runtime as rt
    ctx = rt.SystemContext(config=rt.Config(device=rt.get_device("torq")))
    ctx.add_vm_module(rt.VmModule.copy_buffer(ctx.instance, vmfb.read_bytes()))
    mod = ctx.modules.module
    names = str(mod).split("[", 1)[1].rsplit("]", 1)[0].split(", ")
    fn = mod[next(n for n in names if not n.startswith("__"))]

    def run(x):
        r = fn(np.ascontiguousarray(np.asarray(x, np.float32)))
        r = r[0] if isinstance(r, (tuple, list)) else r
        return np.array(r.to_host() if hasattr(r, "to_host") else r, copy=True)   # a copy: a view pins the NPU's buffer
    return run


def rk_runner(rknn: Path):
    """Rockchip RK3588 NPU through rknnlite: floats in, floats out."""
    from rknnlite.api import RKNNLite
    r = RKNNLite(verbose=False)
    assert r.load_rknn(str(rknn)) == 0, f"rknnlite could not load {rknn}"
    assert r.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0, "rknnlite init_runtime failed"
    return lambda x: np.asarray(r.inference(inputs=[np.ascontiguousarray(np.asarray(x, np.float32).reshape(1, -1))])[0], np.float32)


_KEEP = []


def hailo_runner(hef_path: Path):
    """Hailo-8 / 8L through HailoRT InferVStreams: floats in, the output dequantised to float."""
    from contextlib import ExitStack
    from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams,
                                InputVStreamParams, OutputVStreamParams, VDevice)
    hef = HEF(str(hef_path)); ii = hef.get_input_vstream_infos()[0]
    st = ExitStack(); _KEEP.append(st)
    vd = st.enter_context(VDevice())
    ng = vd.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
    ip = InputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
    op = OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
    st.enter_context(ng.activate(ng.create_params()))
    pipe = st.enter_context(InferVStreams(ng, ip, op))

    def run(x):
        x = np.ascontiguousarray(np.asarray(x, np.float32).reshape((-1,) + tuple(ii.shape)))
        return np.asarray(next(iter(pipe.infer({ii.name: x}).values())), np.float32)
    return run


def runner(model: Path, placement: str, qnn_lib: str | None):
    return {"cpu": lambda: ort_runner(model, None), "qnn": lambda: ort_runner(model, qnn_lib),
            "trt": lambda: trt_runner(model), "dx": lambda: dx_runner(model), "torq": lambda: torq_runner(model),
            "rknn": lambda: rk_runner(model), "hailo": lambda: hailo_runner(model)}[placement]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--placement", required=True, choices=["cpu", "qnn", "trt", "dx", "torq", "rknn", "hailo"])
    ap.add_argument("--qnn-lib", help="libonnxruntime_providers_qnn.so, for --placement qnn")
    a = ap.parse_args()
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)                                    # anything a runtime prints goes to stderr
    run = runner(a.model, a.placement, a.qnn_lib)
    inp = sys.stdin.buffer
    out.write(b"RDY!")
    while True:
        b = inp.read(175 * 4)
        if len(b) < 175 * 4:
            break
        y = np.asarray(run(np.frombuffer(b, np.float32)[None].copy()), np.float32).reshape(-1)[:140]
        out.write(y.tobytes())
