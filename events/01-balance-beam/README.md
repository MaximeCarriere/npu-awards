# Event 1: the balance beam

**What it tests: precision.** A Unitree G1 walks a 20 m beam that narrows from 70 cm to 20 cm, over a pit. Every step of its walking AI is computed on the chip: the simulation sends the robot's state to the board 50 times a second and waits for the answer, so the chip's speed plays no part. Only how exactly it computes moves the robot.

Write-up: [NPU Games, event 1: the balance beam](https://kernwerk.org/blog/npu-games-balance-beam/).

## The course

- 40 planks of 50 cm over a pit 1.2 m deep. The first 2 m are 70 cm wide, then each plank is a little narrower, down to 20 cm at the end.
- A robot is off when its hips drop below 45 cm or it tips more than 53°.
- Every robot gets the same command: walk forward at 0.6 m/s and steer back to the centre line.
- Each chip walks three times: starting straight, and turned 1° to each side. The simulation has no randomness, so the starting angle plays the part of a seed. The mean distance decides.
- With wind: sideways gusts of 3, 6 and 9 N peak (roughly 13, 18 and 22 km/h on a G1), the same gusts at the same moments for every robot.

## Results

`python summary.py` prints them from `results/walks`. Mean ± sample standard deviation of the three walks; error per step is how far the chip's answer is from the original model's on the same input, on average.

| Chip | Build | No wind | 3 N | 6 N | 9 N | Error per step |
|---|---|---|---|---|---|---:|
| NVIDIA Jetson Orin Nano | TensorRT FP16 | 17.9 ± 0.0 m | 14.5 ± 0.3 m | 11.4 ± 0.0 m | 10.7 ± 0.0 m | 0.0% |
| Qualcomm QCS8300 | QNN FP16 | 17.7 ± 0.0 m | 13.2 ± 3.0 m | 11.5 ± 0.0 m | 10.8 ± 0.0 m | 0.9% |
| Rockchip RK3588 | RKNN FP16 | 17.4 ± 0.0 m | 14.6 ± 0.2 m | 11.4 ± 0.0 m | 10.8 ± 0.0 m | 0.3% |
| Hailo-8L (Raspberry Pi 5) | DFC INT8 | 14.1 ± 0.3 m | 7.4 ± 4.4 m | 5.0 ± 3.1 m | 4.4 ± 2.3 m | 13.6% |
| DeepX DX-M1 | DX-COM INT8 | 12.0 ± 1.3 m | 12.4 ± 0.7 m | 11.1 ± 3.4 m | 4.1 ± 0.2 m | 7.2% |
| Synaptics SL2610 | Torq INT8 | 5.7 ± 2.4 m | 3.5 ± 0.2 m | 3.0 ± 0.3 m | 2.8 ± 0.7 m | 11.4% |

The original float model, on a CPU, walks 17.86 m (`python beam.py fp32 out.json`).

**How to read it.** The 16-bit builds walk like the original; the 8-bit builds drift and fall where the beam is still wide. Within each group the order comes down to each toolchain's rounding choices, which a long walk amplifies: three walks show the split between the groups, not the close order within them.

**What we did not try.** Every chip uses its maker's toolchain at standard settings. Better 8-bit builds exist, for example keeping the AI's memory (the LSTM) in 16 bits; we have not tried them here. If you build one that walks further, open a pull request with the build script and the walks.

## Files

```
beam.py           the course and one walk:  python beam.py CHIP OUT.json [YAW_DEG] [WIND_N]
                  CHIP: fp32 (your CPU, no board) or an id from boards.json (the chip in the loop)
beam_race.py      every chip, every start, every wind, then the replay's data (about 5 min with six boards)
summary.py        the table above, from results/walks
results/walks/    each walk: distance, time, whether it fell, footsteps, error per step
replay/           the 3D replay page: open it with any static web server
```

The replay files (`replay/data/lane-*.json`) hold each recorded walk's poses at 25 Hz. The `.frames.npy` files that `beam_race.py` builds them from are not stored; it records them again when you rerun the walks.

## Rerun it

```sh
./scripts/fetch_unitree.sh                              # from the repository's root
python beam.py fp32 /tmp/fp32.json                      # no board: the reference walk
python beam.py hailo /tmp/hailo.json 0 0                # a board in the loop (boards.json)
python beam_race.py /tmp/beam-data                      # the whole event, every chip in boards.json
```

Board ids in `beam_race.py`: `qnn`, `dx`, `trt`, `hailo`, `rknn`, `torq`. To race a different chip, add it to `CHIPS` there and to your `boards.json`.
