# IR-Drop Prediction for Unseen Chips

[![CI](https://github.com/inQuitiVe/MAML-PowerNet/actions/workflows/ci.yml/badge.svg)](https://github.com/inQuitiVe/MAML-PowerNet/actions/workflows/ci.yml)

![The power grid of a chip, layer by layer, and the voltage lost on it: full analysis and prediction](docs/irdrop-chip.webp)

*One of the 5 unseen test chips. Power enters at the supply pads (yellow) and passes through the metal grid to the cells, and part of the voltage is lost on the way. The network predicts this loss from maps of the chip.*

**Why it is needed.** The supply voltage drops on its way through the power grid of a chip, and too much of this IR drop makes the circuit slow or unreliable. A full analysis has to be repeated after every fix. A neural network can estimate the drop from maps of the chip, but it has to work on chips that it was not trained on.

**What it does.** A small network (PowerNet, 6,833 weights) predicts the IR drop of chips it has never seen, and a few known values refine the result. It is tested on 5 unseen chips against kriging, a standard interpolation between known positions.

- **No known value needed.** On a new chip the error is 0.26 mV, 13% of the mean IR drop. Kriging needs 50 known positions to get there.
- **Five times fewer known positions.** With 20 of them, network and kriging together are as accurate as kriging alone with 100.
- **Physics in the network.** The IR drop is proportional to the current. Building this into the network lowered the error by 43%.
- **Fast adaptation with meta-learning.** MAML trains a network so that it adapts quickly to a new chip. With 20 or more known positions and at most 300 steps, its error is 6 to 7% lower than after normal (joint) training, and it is better on all 5 test chips.

![Left: error against the number of known positions. Right: error of MAML relative to joint training for each test chip](docs/results.svg)

## At a glance

| Property | Value |
|---|---|
| Task | IR drop at one position (1 µm) from a window of 31 × 31 tiles around it. One tile is 5 µm wide |
| Inputs | Current, distance to the supply pads, density of the power grid |
| Data | 120 public designs of the [ICCAD 2023 contest](https://github.com/ASU-VDA-Lab/ML-for-IR-drop), static IR drop |
| Network | PowerNet (Xie et al., ASP-DAC 2020), 6,833 weights |
| Adaptation | MAML with second derivatives (Finn et al., ICML 2017), 5 steps in training |
| Test | 5 chips with two power grids each, never used for training or for choosing settings |
| Baselines | Median, kriging, linear regression with kriging, network trained only on the known positions |
| Best result | 0.26 mV without known positions, 0.15 mV with 200. The mean IR drop of the test chips is 1.98 mV |

## Block diagram

```mermaid
flowchart TB
    DATA["120 designs<br/>current, distance, grid density, IR drop"] --> TRAIN["Training<br/>100 artificial designs, 3 real chips"]
    DATA --> VAL["Validation<br/>2 real chips"]
    DATA --> TEST["Test<br/>5 real chips"]
    TRAIN --> JOINT["Joint training"]
    TRAIN --> MAML["MAML"]
    JOINT --> ADAPT["Adaptation to a new chip<br/>0 to 200 known positions"]
    MAML --> ADAPT
    VAL -->|"chooses all settings"| ADAPT
    ADAPT --> ERR["Error at 2,000 other positions"]
    TEST --> ERR
```

## How it was built

The project started in 2023 as a special project at National Taiwan University. It was rebuilt with public data in December 2026, so that everyone can run it.

| Stage | Work | Where |
|---|---|---|
| Project (2023) | PowerNet and MAML for the dynamic IR drop of two designs | [docs/report-2023.pdf](docs/report-2023.pdf), [original-2023/](original-2023/) |
| Method (2026) | Network scaled by the current, MAML with second derivatives, correction by kriging | `irdrop/` |
| Experiment (2026) | 9 networks and 4 baselines on 5 unseen chips | `results/` |
| Verification (2026) | 17 tests, CI | `tests/` |

## Design exploration

These choices were made on the validation chips.

**Put the physics into the network.** On a fixed power grid, twice the current gives twice the IR drop. The usual normalization layers remove exactly this information. We left them out, and divide the current and the IR drop of each chip by its mean current.

| After 300 training steps, one run each | Error on the validation chips |
|---|---|
| With normalization layers | 0.505 mV |
| Without, scaled by the mean current | 0.286 mV |

**With the physics in place, a small window is enough.** With normalization, a window nine times as wide lowered the error from 0.65 to 0.48 mV. Without it, tiles of 5, 9 and 15 µm gave 0.285, 0.291 and 0.294 mV, so the network uses 5 µm.

**MAML works best with small adaptation steps.** We tried six settings. A rate of 0.003 gave 0.200 mV after 600 training steps, and a rate of 0.01 gave 0.220 mV.

**Two ways to use the known positions.** Fine-tuning changes all weights of the network. The other way keeps the network and lets kriging interpolate its remaining error. We built and compared both.

## Architecture

- **Data.** Each window is cut around the position to predict. A fourth map marks what lies inside the chip.
- **Two training methods, the same data.** In every step both methods see the same 8 designs, half real and half artificial, and the same positions.
- **MAML.** The network first adapts to 10 to 100 positions of a design. Its error at 128 other positions then improves the starting point. The adaptation uses a smooth loss, because the gradient of the absolute error jumps when a residual changes its sign.
- **Evaluation.** The learning rate and the number of steps for a new chip are chosen on the validation chips, for each method and each number of known positions. No adaptation at all is one of the choices.

## Design key modules

| Module | What it does |
|---|---|
| `irdrop/data.py` | Converts the contest files, splits the chips, cuts the windows |
| `irdrop/model.py` | PowerNet |
| `irdrop/maml.py` | Adaptation and meta-gradient |
| `irdrop/train.py` | Joint training or MAML |
| `irdrop/baselines.py` | Kriging and linear regression |
| `irdrop/evaluate.py` | Chooses settings on validation, measures the error on the test chips |

## Verification

| What | How | Result | Command |
|---|---|---|---|
| Meta-gradient | Compared with the exact formula for one weight | Equal within 1e-9 | `pytest` |
| Adaptation | Compared with the optimizer of PyTorch | Equal | `pytest` |
| Windows and labels | Compared with a direct cut from the maps | Equal | `pytest` |
| Separation of the chips | Current maps of all 120 designs compared | The 20 real designs are 10 chips with two power grids each. No test chip is a training or validation chip | once, in the review |
| Choice of settings | A case where validation and test prefer different settings | The setting of the validation chips is used | `pytest` |

## Results

Mean absolute error in mV at 2,000 other positions. Each value is the mean of 5 test chips with two power grids each and 3 draws of the known positions. Values of the networks trained on other chips are also the mean of 3 training runs. "And kriging" means that the network is not adapted, and kriging interpolates its remaining error.

| Known positions | 0 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|
| Kriging | | 0.543 | 0.454 | 0.353 | 0.262 | 0.208 | 0.170 |
| Regression and kriging | | 0.432 | 0.341 | 0.267 | 0.220 | 0.195 | 0.164 |
| Network trained on the known positions only | | 0.461 | 0.396 | 0.358 | 0.336 | 0.311 | 0.308 |
| Joint training, fine-tuned | 0.271 | 0.270 | 0.249 | 0.229 | 0.204 | 0.193 | 0.184 |
| Longer joint training, fine-tuned | **0.260** | **0.262** | 0.243 | 0.226 | 0.203 | 0.191 | 0.181 |
| MAML, fine-tuned | 0.416 | 0.268 | 0.237 | 0.212 | 0.190 | 0.179 | 0.171 |
| Joint training and kriging | | 0.267 | 0.241 | 0.214 | 0.183 | 0.166 | 0.151 |
| Longer joint training and kriging | | 0.268 | 0.244 | 0.217 | 0.187 | 0.172 | 0.157 |
| MAML and kriging | | 0.264 | **0.236** | **0.208** | **0.177** | **0.162** | **0.147** |

**What a network learns from other chips replaces known positions.** With 5 known positions, it has half the error of kriging. The same network trained on the known positions only has 0.461 mV, so the gain comes from the other chips. At 200 known positions, network and kriging together are still 13% better than kriging alone.

**Correct the network instead of retraining it.** From 50 known positions on, kriging of the remaining error beats fine-tuning for every training method, and needs no training on the new chip. At 200 known positions it lowers the error of joint training by 18%.

**MAML gets more out of the same known positions.** After fine-tuning with at most 300 steps, it is better than joint training on all 5 test chips from 20 known positions on, even when joint training gets eight times as many steps. With kriging, MAML gives the best result at every number from 10 to 200.

## Run it

Python 3.10 or later. The data set takes about 670 MB to download and is not part of this repository.

```bash
pip install -e '.[test]'
pytest                                                                  # under a minute
python -m irdrop.summary                                                # the results table and more
git clone --depth 1 https://github.com/ASU-VDA-Lab/ML-for-IR-drop.git
python -m irdrop.data ML-for-IR-drop maps                               # about a minute
python -m irdrop.train maps --method joint
python -m irdrop.train maps --method maml
python -m irdrop.evaluate maps models/*.pt                              # validation chips only
python -m irdrop.evaluate maps models/*.pt --test --repeats 3           # with the test chips
```

`--seed 0`, `1` and `2` give the three runs, and `--steps 24000` the longer joint training. Without a model, `irdrop.evaluate` measures the baselines, and `--untrained` measures the network trained on the known positions only.

## Credits

Special project EE 4049 at National Taiwan University, 2023, by 顏柏傑 and 邱啟翰, advised by Prof. James Chien-Mo Li. The network follows Xie et al., "PowerNet", ASP-DAC 2020, and the meta-learning follows Finn et al., "Model-Agnostic Meta-Learning", ICML 2017. The data is from the ICCAD 2023 contest, problem C, BSD 3-Clause license.
