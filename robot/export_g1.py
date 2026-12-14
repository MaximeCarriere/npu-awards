# Unitree G1 walking policy (unitree_rl_gym, BSD-3: deploy/pre_train/g1/motion.pt) as ONNX, one 50 Hz step:
#   obs[1,47], h[1,64], c[1,64] -> action[1,12], h'[1,64], c'[1,64]
# g1_step.onnx:      the LSTM cell written out (Gemm, Sigmoid, Tanh, Mul, Add): what NPUs accept
# g1_step_lstm.onnx: the same with ONNX's LSTM operator, for the runtimes that take it
# Both checked against the original TorchScript over 500 steps.
import torch, numpy as np, onnxruntime as ort
import os; from pathlib import Path
os.chdir(Path(__file__).resolve().parent)   # writes its ONNX files next to this script
ts = torch.jit.load("../third_party/unitree_rl_gym/deploy/pre_train/g1/motion.pt", map_location="cpu").eval()
P = {n: p.detach() for n, p in ts.named_parameters()}
act = dict(ts.actor.named_children())["1"].original_name
print("actor activation:", act)
ACT = {"ELU": torch.nn.functional.elu, "ReLU": torch.relu, "Tanh": torch.tanh}[act]

class Cell(torch.nn.Module):          # one LSTM step, written out: per gate, Gemm on the input + Gemm on the memory
    def __init__(s):
        super().__init__()
        Wi, Wh, b = P["memory.weight_ih_l0"], P["memory.weight_hh_l0"], P["memory.bias_ih_l0"] + P["memory.bias_hh_l0"]
        s.gx = torch.nn.ModuleList(); s.gh = torch.nn.ModuleList()
        for k in range(4):            # PyTorch's gate order: input, forget, cell, output
            lx = torch.nn.Linear(47, 64); lx.weight.data = Wi[64 * k:64 * (k + 1)].clone(); lx.bias.data = b[64 * k:64 * (k + 1)].clone()
            lh = torch.nn.Linear(64, 64); lh.weight.data = Wh[64 * k:64 * (k + 1)].clone(); lh.bias.data = torch.zeros(64)   # a zero bias keeps it a Gemm
            s.gx.append(lx); s.gh.append(lh)
        s.a0 = torch.nn.Linear(64, 32); s.a0.weight.data = P["actor.0.weight"]; s.a0.bias.data = P["actor.0.bias"]
        s.a2 = torch.nn.Linear(32, 12); s.a2.weight.data = P["actor.2.weight"]; s.a2.bias.data = P["actor.2.bias"]
    def forward(s, x, h, c):
        i, f, g, o = [s.gx[k](x) + s.gh[k](h) for k in range(4)]
        c2 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h2 = torch.sigmoid(o) * torch.tanh(c2)
        return s.a2(ACT(s.a0(h2))), h2, c2

class Lstm(torch.nn.Module):          # the same with nn.LSTM
    def __init__(s):
        super().__init__()
        s.m = torch.nn.LSTM(47, 64); s.m.load_state_dict({k[7:]: v for k, v in P.items() if k.startswith("memory.")})
        s.a0 = torch.nn.Linear(64, 32); s.a0.weight.data = P["actor.0.weight"]; s.a0.bias.data = P["actor.0.bias"]
        s.a2 = torch.nn.Linear(32, 12); s.a2.weight.data = P["actor.2.weight"]; s.a2.bias.data = P["actor.2.bias"]
    def forward(s, x, h, c):
        o, (h2, c2) = s.m(x[None], (h[None], c[None]))
        return s.a2(ACT(s.a0(o[0]))), h2[0], c2[0]

x0, h0 = torch.zeros(1, 47), torch.zeros(1, 64)
for M, f in [(Cell(), "g1_step.onnx"), (Lstm(), "g1_step_lstm.onnx")]:
    torch.onnx.export(M.eval(), (x0, h0, h0), f, input_names=["obs", "h", "c"], output_names=["action", "h_out", "c_out"], opset_version=17, dynamo=False)

# check: 500 steps of random-ish observations through the original (it keeps its own state) and both ONNX files
rng = np.random.default_rng(0); xs = rng.normal(0, 1, (500, 47)).astype(np.float32)
ts.hidden_state.zero_(); ts.cell_state.zero_()
ref = np.stack([ts(torch.from_numpy(x)[None]).detach().numpy()[0] for x in xs])
for f in ["g1_step.onnx", "g1_step_lstm.onnx"]:
    s = ort.InferenceSession(f); h = c = np.zeros((1, 64), np.float32); out = []
    for x in xs: a, h, c = s.run(None, {"obs": x[None], "h": h, "c": c}); out.append(a[0])
    import onnx; ops = sorted({n.op_type for n in onnx.load(f).graph.node})
    print(f, "max diff vs original:", float(np.abs(np.stack(out) - ref).max()), "ops:", ops)
