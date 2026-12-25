"""Train a starting point for new designs, jointly or with MAML."""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from . import data
from .maml import meta_step
from .model import PowerNet

DESIGNS_PER_STEP = 8        # half real, half artificial
SUPPORT = (10, 20, 50, 100)
QUERY = 128


def pick(train: dict, generator) -> list:
    """The same choice of designs for both methods."""
    chosen = []
    for prefix in ("real", "fake"):
        names = sorted(n for n in train if n.startswith(prefix))
        if names:
            for i in torch.randint(len(names), (DESIGNS_PER_STEP // 2,), generator=generator):
                chosen.append(train[names[int(i)]])
    return chosen


def mean_error(model, designs: dict, count=2000, seed=1) -> float:
    """Mean absolute error in mV without adaptation, averaged over the designs."""
    generator = torch.Generator().manual_seed(seed)
    errors = []
    with torch.no_grad():
        for name in sorted(designs):
            x, y = designs[name].windows(designs[name].positions(count, generator))
            errors.append((model(x) - y).abs().mean().item() * designs[name].scale)
    return sum(errors) / len(errors)


def train(method, designs, validation, steps, seed, device, lr=3e-3, inner_lr=0.003, inner_steps=5, log=print):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = PowerNet(data.CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr / 20)
    history, start = [], time.time()
    for step in range(1, steps + 1):
        support = SUPPORT[int(torch.randint(len(SUPPORT), (1,), generator=generator))]
        # Both methods see the same number of labels in each step
        batches = [d.windows(d.positions(support + QUERY, generator)) for d in pick(designs, generator)]
        if method == "maml":
            tasks = [(x[:support], y[:support], x[support:], y[support:]) for x, y in batches]
            meta_step(model, optimizer, tasks, inner_steps, inner_lr)
        else:
            x, y = (torch.cat(t) for t in zip(*batches))
            optimizer.zero_grad()
            F.l1_loss(model(x), y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        if step % max(1, steps // 10) == 0:
            history.append((step, mean_error(model, validation)))
            log(f"{method} seed {seed} step {step}: validation {history[-1][1]:.3f} mV without adaptation, "
                f"{time.time() - start:.0f} s")
    return model, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="folder written by irdrop.data")
    parser.add_argument("--method", choices=("joint", "maml"), required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spacing", type=int, default=5, help="size of one tile of the window in um")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--inner-lr", type=float, default=0.003, help="only for MAML")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                        "cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()
    name = f"{args.out}/{args.method}-{args.steps}-tile{args.spacing}-lr{args.lr:g}"
    name += f"-inner{args.inner_lr:g}" if args.method == "maml" else ""
    name += f"-seed{args.seed}"
    if os.path.exists(name + ".pt"):
        parser.error(f"{name}.pt exists")
    names = data.split(data.available(args.data))
    designs = data.load(args.data, names["train"], args.spacing, args.device)
    validation = data.load(args.data, names["validation"], args.spacing, args.device)
    start = time.time()
    model, history = train(args.method, designs, validation, args.steps, args.seed, args.device,
                           lr=args.lr, inner_lr=args.inner_lr, log=lambda t: print(t, flush=True))
    seconds = round(time.time() - start)
    os.makedirs(args.out, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, name + ".pt")
    with open(name + ".json", "w") as f:
        json.dump({**{k: v for k, v in vars(args).items() if k not in ("data", "out")}, "seconds": seconds, "history": history}, f, indent=1)


if __name__ == "__main__":
    main()
