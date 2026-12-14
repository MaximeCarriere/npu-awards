# Building the walking AI for each chip

All the chips run the same network: Unitree's G1 walking AI, one 50 Hz step, packed as one input and one output so every toolchain accepts it:

    robot/g1_packed.onnx:   z[1,175] = [observations 47 | memory h 64 | memory c 64]  ->  y[1,140] = [actions 12 | h' 64 | c' 64]

Each toolchain is used at its standard settings. The 8-bit builds are calibrated on the same 512 recorded walking inputs (`robot/calib_g1.npy`).

```sh
./compile/prepare.sh work        # work/g1_2d.onnx and work/calib_g1.npy, what the scripts below read
```

| Chip | Toolchain | Numbers | How | Run on the board with |
|---|---|---|---|---|
| NVIDIA Jetson | TensorRT | FP16 | nothing to do: `board/serve.py` builds the engine from `robot/g1_step.onnx` on first run | `serve.py g1_step.onnx --placement trt` |
| Qualcomm QCS8300 | QNN, through ONNX Runtime's QNN execution provider | FP16 | nothing to do: the provider compiles `g1_packed.onnx` when it loads | `serve.py g1_packed.onnx --placement qnn --qnn-lib ...` |
| Rockchip RK3588 | rknn-toolkit2 2.5.0 | FP16 | `python compile/rk_g1.py work` | `serve.py model.rknn --placement rknn` |
| Hailo-8L | Hailo Dataflow Compiler | INT8 | `python compile/hailo_g1.py work` | `serve.py g1.hef --placement hailo` |
| DeepX DX-M1 | DX-COM | INT8 | `python compile/dx_g1.py work` | `serve.py g1.dxnn --placement dx` |
| Synaptics SL2610 | Synaptics' quantiser and torq-compile 2.3.0 | INT8 | `python compile/torq_g1.py work` | `serve.py g1.vmfb --placement torq` |

Run each script in the Python environment where that maker's toolchain is installed. The toolchains are not included here; get them from each maker.

Want to try a better build? Keep the same input and output, write a script next to these, and compare: `events/01-balance-beam/beam.py` reports the build's error per step against the float model, and how far its robot walks.
