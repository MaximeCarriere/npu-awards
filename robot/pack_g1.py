"""The G1 step as one input and one output, for the NPU runners:
    z[1,175] = [obs 47 | h 64 | c 64]  ->  y[1,140] = [action 12 | h' 64 | c' 64]
Each gate is one Gemm over all of z (the c columns weighted 0); c is picked out by a Gemm with a 0/1
matrix. Same maths as motion.pt; checked over 500 steps. -> g1_packed.onnx
"""
import numpy as np, torch, onnxruntime as ort
import os; from pathlib import Path
os.chdir(Path(__file__).resolve().parent)   # writes its ONNX files next to this script
ts = torch.jit.load("../third_party/unitree_rl_gym/deploy/pre_train/g1/motion.pt", map_location="cpu").eval()
P = {n: p.detach() for n, p in ts.named_parameters()}
Wi, Wh, b = P["memory.weight_ih_l0"], P["memory.weight_hh_l0"], P["memory.bias_ih_l0"] + P["memory.bias_hh_l0"]
class Packed(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.g = torch.nn.ModuleList()
        for k in range(4):
            l = torch.nn.Linear(175, 64); W = torch.zeros(64, 175)
            W[:, :47] = Wi[64 * k:64 * (k + 1)]; W[:, 47:111] = Wh[64 * k:64 * (k + 1)]
            l.weight.data = W; l.bias.data = b[64 * k:64 * (k + 1)].clone(); s.g.append(l)
        s.sel = torch.nn.Linear(175, 64); S = torch.zeros(64, 175); S[torch.arange(64), 111 + torch.arange(64)] = 1
        s.sel.weight.data = S; s.sel.bias.data = torch.zeros(64)
        s.a0 = torch.nn.Linear(64, 32); s.a0.weight.data = P["actor.0.weight"]; s.a0.bias.data = P["actor.0.bias"]
        s.a2 = torch.nn.Linear(32, 12); s.a2.weight.data = P["actor.2.weight"]; s.a2.bias.data = P["actor.2.bias"]
    def forward(s, z):
        i, f, g, o = [l(z) for l in s.g]; c = s.sel(z)
        c2 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h2 = torch.sigmoid(o) * torch.tanh(c2)
        return torch.cat([s.a2(torch.nn.functional.elu(s.a0(h2))), h2, c2], dim=1)
torch.onnx.export(Packed().eval(), (torch.zeros(1, 175),), "g1_packed.onnx", input_names=["z"], output_names=["y"], opset_version=13, dynamo=False)
rng = np.random.default_rng(0); xs = rng.normal(0, 1, (500, 47)).astype(np.float32)
ts.hidden_state.zero_(); ts.cell_state.zero_()
ref = np.stack([ts(torch.from_numpy(x)[None]).detach().numpy()[0] for x in xs])
s = ort.InferenceSession("g1_packed.onnx"); h = c = np.zeros(64, np.float32); out = []
for x in xs:
    y = s.run(None, {"z": np.concatenate([x, h, c])[None]})[0][0]; out.append(y[:12]); h, c = y[12:76], y[76:]
import onnx; print("max diff vs original", float(np.abs(np.stack(out) - ref).max()), sorted({n.op_type for n in onnx.load("g1_packed.onnx").graph.node}))
