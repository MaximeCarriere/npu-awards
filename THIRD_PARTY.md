# Third-party material

| What | Where | From | Licence |
|---|---|---|---|
| Unitree G1 robot model (MuJoCo) and walking AI (`motion.pt`) | `third_party/unitree_rl_gym`, fetched by `scripts/fetch_unitree.sh`, not stored here | [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), commit `276801e` | BSD-3-Clause, [LICENSES/unitree_rl_gym-BSD-3-Clause.txt](LICENSES/unitree_rl_gym-BSD-3-Clause.txt) |
| `robot/g1_step.onnx`, `robot/g1_packed.onnx` | `robot/` | derived from Unitree's `motion.pt` by `export_g1.py` and `pack_g1.py` | BSD-3-Clause, as above |
| `robot/g1sim.py` | `robot/` | a port of `deploy/deploy_mujoco/deploy_mujoco.py` in unitree_rl_gym | BSD-3-Clause, as above, for the ported parts |
| The robot's meshes in the replays (`replay/data/g1.json`) | `events/*/replay/data` | Unitree's G1 meshes, simplified by `robot/export_vis.py` | BSD-3-Clause, as above |
| three.js | `events/*/replay/vendor` | [mrdoob/three.js](https://github.com/mrdoob/three.js) | MIT, [LICENSES/three.js-MIT.txt](LICENSES/three.js-MIT.txt) |
| Geist | `events/*/replay/fonts` | [vercel/geist-font](https://github.com/vercel/geist-font) | SIL OFL 1.1, [LICENSES/Geist-OFL-1.1.txt](LICENSES/Geist-OFL-1.1.txt) |
| iA Writer Quattro S | `events/*/replay/fonts` | [iaolo/iA-Fonts](https://github.com/iaolo/iA-Fonts) | SIL OFL 1.1, [LICENSES/iA-Writer-Quattro-OFL-1.1.txt](LICENSES/iA-Writer-Quattro-OFL-1.1.txt) |
| Noto Sans (one glyph) | `events/*/replay/fonts` | [notofonts](https://github.com/notofonts/latin-greek-cyrillic) | SIL OFL 1.1, [LICENSES/NotoSans-OFL-1.1.txt](LICENSES/NotoSans-OFL-1.1.txt) |

The chip makers' toolchains and runtimes (TensorRT, QNN, RKNN toolkit, Hailo Dataflow Compiler and HailoRT, DX-COM and dx_engine, Synaptics' Torq compiler and runtime) are not included: install them from each maker. The models we compiled with them are not included either; `compile/` rebuilds them.
