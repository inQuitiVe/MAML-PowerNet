# IR-Drop Prediction for Unseen Chips

[![CI](https://github.com/inQuitiVe/MAML-PowerNet/actions/workflows/ci.yml/badge.svg)](https://github.com/inQuitiVe/MAML-PowerNet/actions/workflows/ci.yml)

**Why it is needed.** The supply voltage drops on its way through the power grid of a chip, and too much of this IR drop makes the circuit slow or unreliable. A full analysis has to be repeated after every fix. A neural network can predict the drop faster, but a network trained on some chips is usually less accurate on a new one. In our project of 2023, the average error was 19 mV on one design and 122 mV on another.

**What we built.** A test of one question: if the IR drop of a new chip is known at only 5 to 200 positions, what is the best way to predict the rest? It compares a PowerNet trained in the usual way, a PowerNet trained with meta-learning (MAML), which prepares a network for fast adaptation, and interpolation without a network. The 5 test chips are never used for training or for choosing settings.

> **Status, December 2026.** The code is complete and tested. The final comparison is running, and its results are not in this README yet.

## At a glance

| Property | Value |
|---|---|
| Task | IR drop at one position (1 µm) from a window of 31 × 31 tiles around it |
| Inputs | Current, distance to the supply pads, density of the power grid |
| Data | 120 public designs of the [ICCAD 2023 contest](https://github.com/ASU-VDA-Lab/ML-for-IR-drop), static IR drop |
| Network | PowerNet (Xie et al., ASP-DAC 2020), 6,833 weights |
| Adaptation | MAML with second derivatives (Finn et al., ICML 2017), 5 steps |
| Baselines | Median, kriging, linear regression with kriging, network trained only on the known positions |

## Block diagram

```mermaid
flowchart TB
    DATA["120 designs<br/>current, distance, grid density, IR drop"] --> TRAIN["Training<br/>100 artificial designs, 3 real chips"]
    DATA --> VAL["Validation<br/>2 real chips"]
    DATA --> TEST["Test<br/>5 real chips"]
    TRAIN --> JOINT["Joint training"]
    TRAIN --> MAML["MAML"]
    JOINT --> ADAPT["Adaptation to a new chip<br/>5 to 200 known positions"]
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

**The size of the window matters less than it seemed.** With normalization, a window nine times as wide reduced the error from 0.65 to 0.48 mV after 300 steps. Without it, tiles of 5, 9 and 15 µm gave 0.285, 0.291 and 0.294 mV after 600 steps. The larger window had only made up for the missing size of the current. The code uses 5 µm.

**A fair baseline.** A simple interpolation is easy to beat. Kriging, a standard method for spatial data, has a third less error than our first interpolation at 200 known positions, so a network has to be compared with kriging.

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

**Not covered.** The final comparison has not been run. There are only 5 test chips, so small differences between methods will not be conclusive. The known positions are spread at random over the chip, and how a designer would obtain them is not studied. The data is static IR drop, not the dynamic IR drop of 2023.

## Run it

Python 3.10 or later. The data set takes about 670 MB to download and is not part of this repository.

```bash
pip install -e '.[test]'
pytest                                                                  # under a minute
git clone --depth 1 https://github.com/ASU-VDA-Lab/ML-for-IR-drop.git
python -m irdrop.data ML-for-IR-drop maps                               # about a minute
python -m irdrop.train maps --method joint
python -m irdrop.train maps --method maml
python -m irdrop.evaluate maps models/*.pt                              # validation chips only
python -m irdrop.evaluate maps models/*.pt --test                       # with the test chips
```

## Credits

Special project EE 4049 at National Taiwan University, 2023, by 顏柏傑 and 邱啟翰, advised by Prof. James Chien-Mo Li. The network follows Xie et al., "PowerNet", ASP-DAC 2020, and the meta-learning follows Finn et al., "Model-Agnostic Meta-Learning", ICML 2017. The data is from the ICCAD 2023 contest, problem C, BSD 3-Clause license.
