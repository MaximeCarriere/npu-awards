# NPU Awards

The code and results of the **NPU Games**: six AI chips each drive the same simulated humanoid robot, a Unitree G1, through a series of events. Each event tests one thing a chip does, and only that. The robot, the walking AI and the course are the same for every chip; only the chip changes.

Written up on [kernwerk.org](https://kernwerk.org/blog/), one post per event. Each event is published here once its post is out.

## The events

| | Event | What it tests | Post | Code |
|:-:|---|---|---|---|
| 1 | **Balance beam** | Precision: how exact the chip's numbers are | [the balance beam](https://kernwerk.org/blog/npu-games-balance-beam/) | [`events/01-balance-beam`](events/01-balance-beam/) |
| 2 | **Dodgeball** | Sight: how many camera images the chip can read | [the dodgeball sprint](https://kernwerk.org/blog/npu-games-dodgeball/) | [`events/02-dodgeball`](events/02-dodgeball/) |
| 3 | Tug-of-war | Capacity: how many robots one chip can drive at once | coming soon | |
| 4 | Marathon | Energy: how far one battery carries the robot | coming soon | |

## Medal table

After event 2 of 4:

| Chip | 🥇 | 🥈 | 🥉 | Balance beam | Dodgeball |
|---|:-:|:-:|:-:|---|---|
| **NVIDIA** Jetson Orin Nano | 1 | 1 | | 🥇 17.9 m | 🥈 8.60 |
| **Rockchip** RK3588 | 1 | | 1 | 🥉 17.4 m | 🥇 8.90 |
| **Qualcomm** QCS8300 | | 1 | 1 | 🥈 17.7 m | 🥉 8.45 |
| **DeepX** DX-M1 | | | | 12.0 m | 8.40 |
| **Hailo**-8L on a Raspberry Pi 5 | | | | 14.1 m | 5.85 |
| **Synaptics** SL2610 | | | | 5.7 m | 5.70 |

Balance beam: distance walked, mean of 3 walks. Dodgeball: balls avoided out of 10, mean of 20 races. Each event's README gives the builds and the spread.

Every chip runs its maker's toolchain at its standard settings. These are results for the builds we tested, not a verdict on what each chip can do: a better build can move a chip up, and each event's README says what we did and did not try.

## The pieces

```
robot/            the G1, its walking AI and the simulation shared by every event
  g1sim.py          the G1 in MuJoCo with Unitree's walking AI (a port of their deploy_mujoco.py)
  chip.py           a chip in the loop: each walking step computed on a board, over ssh
  export_g1.py      Unitree's policy (motion.pt) to ONNX, one step: g1_step.onnx
  pack_g1.py        the same step as one input and one output for NPUs: g1_packed.onnx
  export_vis.py     the robot's meshes for the browser replays
  calib_g1.npy      512 recorded walking inputs, to calibrate the 8-bit builds
  g1_seq.npy        a recorded walk, 1,500 steps, to check a build's answers
board/serve.py    runs on the board: the walking AI on its accelerator, one step per request
compile/          one script per toolchain, to build the walking AI for each chip
events/NN-name/   one folder per event: the course, the race, the results and the 3D replay
scripts/          fetch_unitree.sh: Unitree's robot model and walking AI, at the commit we used
```

## Quick start, no board needed

```sh
./scripts/fetch_unitree.sh                 # Unitree's G1 model and walking AI (BSD-3), ~80 MB
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd events/01-balance-beam
python summary.py                          # the published results, from results/walks
python beam.py fp32 /tmp/fp32.json         # the reference walk on your CPU: 17.86 m
python -m http.server -d replay            # the 3D replay at http://localhost:8000
cd ../02-dodgeball && python summary.py     # event 2: the published results, and its replay the same way
```

## With your own boards

1. Build the walking AI for your chip: see [`compile/`](compile/).
2. Copy `board/serve.py` and the built model to the board, with the board's runtime installed.
3. Copy `boards.example.json` to `boards.json` and fill in each board's ssh host and command.
4. Run an event with the chip in the loop, for example `python beam.py hailo walk.json`.

`board/serve.py` is a trimmed copy of the harness we ran on our boards; in this form it has been tested on the CPU path. If a vendor runner needs a fix on your board, a pull request is welcome.

Your board does not need to be one of the six. Any chip that can run `g1_packed.onnx` (175 floats in, 140 out) can enter: add a runner to `board/serve.py`.

## Licence

Our code is under the [Apache License 2.0](LICENSE). The robot model and walking AI are Unitree's, under BSD-3, fetched rather than copied here; the ONNX files in `robot/` are derived from that walking AI and carry its licence too. See [THIRD_PARTY.md](THIRD_PARTY.md).
