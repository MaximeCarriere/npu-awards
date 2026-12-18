# Event 2: the dodgeball sprint

**What it tests: sight.** How many camera images a chip can read, and whether reading each one sooner helps. A Unitree G1 runs while ten 3 kg balls are thrown at it, two at a time. It can only dodge a ball it sees, and it sees through cameras its chip has to keep up with.

Write-up: [NPU Games, event 2: the dodgeball sprint](https://kernwerk.org/blog/npu-games-dodgeball/).

## The course

- Each robot runs, told to go at 1.2 m/s, while 10 balls of 3 kg are thrown at it, two at a time from different directions, a pair every 1.2 to 1.8 s. Each ball comes from 7 m away at 5.5 m/s, at chest height, aimed where the robot will be. Every robot faces the same throws.
- Each camera sees 60° and 15 m, and takes an image every 1/60 s. A ball in view is known once the chip has answered that image, after a time drawn from that chip's measured times per image. The walking AI's answers reach the motors after that chip's measured time for one step.
- A ball seen in time is dodged: the robot brakes for one from the side, and steps aside for one from ahead or behind. A ball not seen hits it, as a real collision in MuJoCo; if it knocks the robot over, it stays down 2 s.
- **Round 1:** one camera each, looking ahead. What differs is only how soon each chip answers.
- **Round 2 (the medals):** as many cameras as the chip can read, one for every 60 images a second, up to six. Six cameras see all around.
- Score: balls avoided out of 10, mean ± sample standard deviation over 20 races.

The chips run two AIs: the walking AI, and an object detector, YOLOv8n at 320 × 320 (Ultralytics, AGPL-3.0), for every camera. The detector's times were measured on each board with the maker's toolchain; for Synaptics, the YOLOv8n build that Synaptics ships for the SL2610, run through our own capture loop with the NPU and CPU clocks held at their maximum (the note in `results/timings/coral/det-v8o-torq.json`).

## Results

`python summary.py` prints them from `results/`.

**Round 2, the medals:**

| | Chip | Cameras | Balls avoided, out of 10 |
|:-:|---|:-:|---|
| 🥇 | Rockchip RK3588 | 6 | 8.90 ± 1.3 |
| 🥈 | NVIDIA Jetson Orin Nano | 6 | 8.60 ± 1.6 |
| 🥉 | Qualcomm QCS8300 | 6 | 8.45 ± 1.7 |
| | DeepX DX-M1 | 6 | 8.40 ± 1.8 |
| 5= | Hailo-8L (Raspberry Pi 5) | 1 | 5.85 ± 1.1 |
| 5= | Synaptics SL2610 | 1 | 5.70 ± 1.3 |

**Round 1, one camera each:** all six avoid 5.55 to 5.85 balls, with times per image from 1.9 to 15.5 ms. The gaps are a fifth of the spread between races.

**The speed check:** one camera ahead, every ball from the front, faster and faster (3 to 11 m/s, 20 races of 6 balls per speed). Every robot dodges every ball up to 4 m/s and roughly half at 8 m/s, and we see no consistent link between a chip's time per image and how often its robot dodges. Here, the legs set the limit: the walking AI needs about 0.6 s before its sidestep really moves the robot, and the chips' 2 to 16 ms are a few percent of the time a ball is in the air.

**The joint check:** the timings above were measured with the detector and the walking AI apart. We ran both at once on Rockchip, the chip closest to its limit with its cameras, and on Synaptics: the detector slowed by under 1 ms per image, the walking AI still answered within 12 ms of its 20 ms step, and each kept the same number of cameras (`results/joint/`). On the Synaptics runtime we used (torq 2.3.0), the two models must take turns on the NPU: called from two threads at once, the walking AI's calls failed.

**How to read it.** In this race, camera coverage sets the score: the clear gap is between six cameras and one. The order of the four six-camera chips is closer than their spread, and Hailo and Synaptics are level. These are the result of 20 races, not evidence that one chip is faster in general.

**What we did not try.** Every chip uses its maker's toolchain at standard settings, except for Synaptics' capture loop above. A faster build can give a chip more cameras. We did not measure the detector's accuracy beyond one test image per chip (`*.out.check.json`).

## Files

```
dodge.py          the race: robot, cameras, throws, dodges        python dodge.py 1:10 6:10  (cameras:ms per image)
dodge_race.py     round 2 for every chip, then the replay's data  python dodge_race.py OUTDIR
round1.py         round 1, one camera each                        python round1.py OUT.json
speed_check.py    balls from the front, 3 to 11 m/s               python speed_check.py OUT.json
summary.py        the results above, from results/
results/timings/  each chip's measured times: detector (one image at a time and 1 to 6 streams at once) and walking AI
results/round1.json, round2.json, speed_check.json    every race: balls avoided (and falls in round 2)
results/joint/    the joint check on Rockchip and Synaptics
replay/           the 3D replay of race 10 of round 2: open it with any static web server
```

The races need no board: they replay each chip's measured timings. `dodge_race.py`, `round1.py` and `speed_check.py` give back the published results exactly (about 2, 1 and 5 minutes on 8 cores).

## Rerun it

```sh
./scripts/fetch_unitree.sh                       # from the repository's root
cd events/02-dodgeball
python summary.py                                # the published results
python dodge.py 1:10 6:10                        # one race: 1 camera and 6 cameras, 10 ms per image
python dodge_race.py /tmp/dodge                  # round 2 and the replay's data
python -m http.server -d replay                  # the 3D replay at http://localhost:8000
```

To enter your own chip, measure its detector (time per image, one at a time, and images a second with 1 to 6 streams at once) and its walking-AI step, in the format of `results/timings/`, and add it to `CHIPS` in `dodge_race.py`.
