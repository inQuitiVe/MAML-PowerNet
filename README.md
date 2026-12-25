# IR-Drop Prediction for Unseen Chips

[![CI](https://github.com/inQuitiVe/MAML-PowerNet/actions/workflows/ci.yml/badge.svg)](https://github.com/inQuitiVe/MAML-PowerNet/actions/workflows/ci.yml)

**Why it is needed.** The supply voltage drops on its way through the power grid of a chip, and too much of this IR drop makes the circuit slow or unreliable. A full analysis has to be repeated after every fix. A neural network can estimate the drop from maps of the chip, but it has to work on chips that it was not trained on.

**What we found.** We trained a small network (PowerNet) on other chips and tested it on 5 chips it had never seen. Kriging is a standard interpolation between positions where the IR drop is already known.

- **The network saves known positions.** Without any known value on the new chip, its error is 0.26 mV. Kriging needs 50 known positions for that, and our best method without a network needs more than 20. With 20 known positions, network and kriging together reach 0.21 mV, and kriging alone needs 100.
- **Meta-learning helps a little.** MAML trains a network so that it adapts quickly to a new chip. From 20 known positions on, its error is 6 to 7% lower than after normal (joint) training when all weights are adapted, and about 3% lower when kriging corrects the network.

![Left: error against the number of known positions. Right: error of MAML relative to the better joint training for each test chip](docs/results.svg)

This started as a student project in 2023. The code, the experiment and the tests were written new in December 2026.

## At a glance

| Property | Value |
|---|---|
| Task | IR drop at one position (1 µm) from a window of 31 × 31 tiles around it. One tile is 5 µm wide |
| Inputs | Current, distance to the supply pads, density of the power grid |
| Data | 120 public designs of the [ICCAD 2023 contest](https://github.com/ASU-VDA-Lab/ML-for-IR-drop), static IR drop |
| Network | PowerNet (Xie et al., ASP-DAC 2020), 6,833 weights |
| Adaptation | MAML with second derivatives (Finn et al., ICML 2017), 5 steps in training |
| Baselines | Median, kriging, linear regression with kriging, network trained only on the known positions |
| Best result | 0.26 mV without known positions (longer joint training), 0.15 mV with 200 (MAML and kriging). The mean IR drop of the test chips is 1.98 mV |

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

## What we did

The project started in 2023 as a special project at National Taiwan University. The repository held only a part of that code. It was rebuilt in December 2026 with public data.

| Stage | Work | Where |
|---|---|---|
| Project (2023) | PowerNet and MAML on two designs, b19 and MIPS | [docs/report-2023.pdf](docs/report-2023.pdf), [original-2023/](original-2023/) |
| Review (2026) | Seven errors in the code of 2023 | [original-2023/README.md](original-2023/README.md) |
| Rebuild (2026) | Data, network, MAML and evaluation written new | `irdrop/` |
| Experiment (2026) | 9 trained networks and 4 baselines on 5 unseen chips | `results/` |
| Verification (2026) | 17 tests, CI | `tests/` |

**Results of 2023.** MAML did not help. The project used dynamic IR drop, so these numbers cannot be compared with the new ones.

| Mean absolute error | b19 | MIPS |
|---|---|---|
| PowerNet | 19.43 mV | 121.55 mV |
| PowerNet with MAML | 26.47 mV | 143.72 mV |

The file from that time that was kept labels each cell with the remaining voltage, and the code used this value as the drop. This is one of several errors that could affect the results, and it is why the question is asked again here.

## Design exploration

These choices were made on the validation chips.

**Normalization hides the current.** On a fixed power grid, twice the current gives twice the IR drop. The first version of the network normalized each layer, which removes the size of the current. The new one has no normalization, and divides the current and the IR drop of each chip by its mean current.

| After 300 training steps, one run each | Error on the validation chips |
|---|---|
| With normalization layers | 0.505 mV |
| Without, scaled by the mean current | 0.286 mV |

**The size of the window matters less than it seemed.** With normalization, a window nine times as wide reduced the error from 0.65 to 0.48 mV after 300 steps. Without it, tiles of 5, 9 and 15 µm gave 0.285, 0.291 and 0.294 mV after 600 steps, one run each. So the larger window probably made up for the missing size of the current. The code uses 5 µm.

**MAML needs a small learning rate for the adaptation.** Our first three settings for MAML were worse than joint training. In a second round, with up to 300 instead of 100 steps for the adaptation, a smaller rate was better. The best rate, 0.003, is the smallest one we tried.

| MAML after 600 steps, one run each | Error after fine-tuning, mean of all numbers of known positions |
|---|---|
| Adaptation rate 0.01, training rate 0.001 | 0.224 mV |
| Adaptation rate 0.01, training rate 0.003 | 0.220 mV |
| Adaptation rate 0.003, training rate 0.001 | 0.207 mV |
| Adaptation rate 0.003, training rate 0.003 | 0.200 mV |

**A fair baseline.** A simple interpolation is easy to beat, so the network is compared with kriging, and with kriging after a linear regression on the maps.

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

**Not covered.** There are only 5 test chips, so the differences between MAML and joint training are a tendency and not a proof. The known positions are spread at random over the chip, and how a designer would obtain them is not studied. The data is static IR drop, not the dynamic IR drop of 2023. The error is an average over the chip, and the positions with the highest IR drop were not measured separately. The time of a prediction was not measured either.

## Results

Mean absolute error in mV at 2,000 other positions. Each value is the mean of 5 test chips with two power grids each and 3 draws of the known positions. Values of the networks trained on other chips are also the mean of 3 training runs. "And kriging" means that the network is not adapted, and kriging interpolates its remaining error.

| Known positions | 0 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|
| Median of the known positions | | 0.612 | 0.580 | 0.564 | 0.549 | 0.547 | 0.545 |
| Kriging | | 0.543 | 0.454 | 0.353 | 0.262 | 0.208 | 0.170 |
| Regression and kriging | | 0.432 | 0.341 | 0.267 | 0.220 | 0.195 | 0.164 |
| Network trained on the known positions only | | 0.461 | 0.396 | 0.358 | 0.336 | 0.311 | 0.308 |
| Joint training, fine-tuned | 0.271 | 0.270 | 0.249 | 0.229 | 0.204 | 0.193 | 0.184 |
| Longer joint training, fine-tuned | **0.260** | **0.262** | 0.243 | 0.226 | 0.203 | 0.191 | 0.181 |
| MAML, fine-tuned | 0.416 | 0.268 | 0.237 | 0.212 | 0.190 | 0.179 | 0.171 |
| Joint training and kriging | | 0.267 | 0.241 | 0.214 | 0.183 | 0.166 | 0.151 |
| Longer joint training and kriging | | 0.268 | 0.244 | 0.217 | 0.187 | 0.172 | 0.157 |
| MAML and kriging | | 0.264 | **0.236** | **0.208** | **0.177** | **0.162** | **0.147** |

**Knowledge from other chips matters more than the training method.** With 5 known positions, every trained network has about half the error of kriging. The same network trained on the known positions only is far behind, so the gain comes from the other chips. The gain shrinks with more known positions, and at 200 MAML with kriging is 13% better than kriging alone.

**A few known positions do not improve the network.** Joint training has the same error with 0 and with 5 known positions. The network of MAML is a starting point and not a finished predictor. Without known positions its error is 0.416 mV, and 5 of them are enough to bring it to 0.268 mV.

**MAML helps, but from 50 known positions on the choice of the adaptation matters more.** For joint training with 200 known positions, kriging instead of fine-tuning lowers the error by 18%, and MAML instead of joint training by 7%. The table compares MAML with the better of the two joint trainings and gives the number of test chips on which MAML is better.

| Known positions | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| Fine-tuned, against longer joint training | +2.2%, 1/5 | -2.2%, 4/5 | -6.3%, 5/5 | -6.7%, 5/5 | -6.6%, 5/5 | -5.5%, 5/5 |
| And kriging, against joint training | -1.0%, 3/5 | -2.4%, 4/5 | -2.8%, 2/5 | -3.5%, 5/5 | -2.7%, 4/5 | -2.5%, 5/5 |

**Compared with the contest.** The organizers published the mean absolute errors for the same ten test designs. The best three entries have 0.135, 0.150 and 0.238 mV without known positions, so our 0.26 mV is not the state of the art. Our network has 6,833 weights and was chosen to compare the training methods.

**The cost.** One MAML run took 46 to 56 minutes on an Apple M4. Joint training took 7 to 10 minutes with the same number of steps, and 36 to 39 minutes with eight times as many. Other programs ran at the same time, so these times are approximate.

## Run it

Python 3.10 or later. The data set takes about 670 MB to download and is not part of this repository.

```bash
pip install -e '.[test]'
pytest                                                                  # under a minute
python -m irdrop.summary                                                # tables above, from results/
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
