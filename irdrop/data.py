"""Maps of the ICCAD 2023 contest benchmarks (problem C) and windows from them."""

import argparse
import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

# Two test cases are the same chip with two power grids. The hidden cases of the
# contest are other chips than the public ones.
VALIDATION = ("real5", "real6", "real11", "real12")
CHANNELS = 4        # current, distance to the supply pads, grid density, inside the chip
WINDOW = 31


def _files(root: str) -> dict:
    """Name of each design -> its CSV files in the order current, distance, density, IR drop."""
    designs = {}
    for path in glob.glob(f"{root}/benchmarks/fake-circuit-data/*_current.csv"):
        base = path[: -len("_current.csv")]
        name = "fake" + re.search(r"(\d+)$", base).group(1)
        designs[name] = [f"{base}_{m}.csv" for m in ("current", "eff_dist", "pdn_density", "ir_drop")]
    for folder, prefix in (("real-circuit-data", "real"), ("hidden-real-circuit-data", "test")):
        for path in glob.glob(f"{root}/benchmarks/{folder}/testcase*/"):
            name = prefix + re.search(r"(\d+)/$", path).group(1)
            designs[name] = [f"{path}{m}.csv" for m in ("current_map", "eff_dist_map", "pdn_density", "ir_drop_map")]
    return designs


def _convert(job) -> str:
    paths, out = job
    maps = np.stack([np.loadtxt(p, delimiter=",", dtype=np.float32) for p in paths])
    np.save(out, maps)
    return out


def split(names) -> dict:
    """Designs for training, for choosing the settings, and for the final test."""
    names = sorted(names)
    return {
        "test": [n for n in names if n.startswith("test")],
        "validation": [n for n in names if n in VALIDATION],
        "train": [n for n in names if not n.startswith("test") and n not in VALIDATION],
    }


class Design:
    """One chip with one power grid. Windows are cut around single positions.

    On a fixed grid the IR drop is proportional to the current. Currents and
    labels are therefore divided by the mean current of the chip, `scale`, and
    an error is multiplied by it to get mV.
    """

    def __init__(self, maps: np.ndarray, spacing: int, device="cpu"):
        if spacing % 2 == 0:
            raise ValueError("the spacing must be odd, so that a tile has a middle")
        current, distance, density, drop = torch.from_numpy(np.asarray(maps, dtype=np.float32))
        self.shape = drop.shape
        self.scale = float(current.mean()) * 1e7                    # in units of 0.1 uA per um^2
        self.drop = (drop * 1000 / self.scale).to(device)
        inputs = torch.stack([current * 1e7 / self.scale, distance / 10, density / 3, torch.ones_like(drop)])
        self.half = WINDOW // 2 * spacing
        # A window has 31 x 31 tiles. Each tile is the mean over spacing x spacing um.
        p = self.half + spacing // 2
        inputs = F.pad(inputs, (p, p, p, p))
        if spacing > 1:
            inputs = F.avg_pool2d(inputs, spacing, stride=1)
        inputs[0] = torch.log1p(inputs[0])
        self.inputs = inputs.to(device)
        self.offsets = torch.arange(WINDOW, device=device) * spacing

    def positions(self, count: int, generator: torch.Generator) -> torch.Tensor:
        h, w = self.shape
        flat = torch.randint(h * w, (count,), generator=generator)
        return torch.stack([flat // w, flat % w], 1).to(self.drop.device)

    def windows(self, positions: torch.Tensor):
        """Inputs (n, channels, 31, 31) and labels (n) at the positions (row, column)."""
        rows = positions[:, 0, None] + self.offsets
        cols = positions[:, 1, None] + self.offsets
        x = self.inputs[:, rows[:, :, None], cols[:, None, :]].transpose(0, 1)
        return x, self.drop[positions[:, 0], positions[:, 1]]


def load(folder: str, names, spacing: int, device="cpu") -> dict:
    return {n: Design(np.load(f"{folder}/{n}.npy"), spacing, device) for n in names}


def available(folder: str) -> list:
    names = [os.path.basename(p)[:-4] for p in glob.glob(f"{folder}/*.npy")]
    if not names:
        raise SystemExit(f"no designs in {folder}, run irdrop.data first")
    return names


def chip(name: str) -> str:
    """Test cases 1 and 2, 3 and 4, ... are one chip."""
    prefix, number = re.fullmatch(r"([a-z]+)(\d+)", name).groups()
    return name if prefix == "fake" else f"{prefix}-chip{(int(number) + 1) // 2}"


def main():
    parser = argparse.ArgumentParser(description="Convert the CSV files of the contest to .npy")
    parser.add_argument("source", help="clone of github.com/ASU-VDA-Lab/ML-for-IR-drop")
    parser.add_argument("target", help="folder for the .npy files")
    args = parser.parse_args()
    os.makedirs(args.target, exist_ok=True)
    jobs = [(paths, f"{args.target}/{name}.npy") for name, paths in sorted(_files(args.source).items())]
    if not jobs:
        parser.error(f"no benchmarks in {args.source}")
    with ProcessPoolExecutor() as pool:
        for i, _ in enumerate(pool.map(_convert, jobs), 1):
            print(f"\r{i} of {len(jobs)} designs", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
