"""Error on an unseen chip when the IR drop is known at only a few positions.

Every setting is chosen on the validation chips. The test chips are read only
with --test, once the settings of the training are final.
"""

import argparse
import itertools
import json
import math
import os

import torch
from torch.func import functional_call

from . import data
from .baselines import kriging, ridge
from .maml import adapt
from .model import PowerNet

LABELS = (5, 10, 20, 50, 100, 200)
QUERY = 2000
RATES = (0.001, 0.003, 0.01, 0.03)
STEPS = (0, 1, 5, 20, 100, 300)
KRIGING = tuple(itertools.product((30, 100, 300, 1000, 3000), (0.0001, 0.001, 0.01, 0.1)))
RIDGE = (0.1, 1, 10, 100)


def draws(designs, labels, repeats, seed):
    """The same positions for every method. More labels include the fewer ones."""
    for d, name in enumerate(sorted(designs)):
        for r in range(repeats):
            generator = torch.Generator().manual_seed(seed + 1000 * d + r)
            support = designs[name].positions(max(LABELS), generator)[:labels]
            query = designs[name].positions(QUERY, generator)
            yield name, designs[name], support, query


def fine_tune(model, settings):
    """Adapt all weights. The settings are pairs (rate, steps)."""
    def errors(design, support, query):
        (sx, sy), (qx, qy) = design.windows(support), design.windows(query)
        result = {}
        for rate in sorted({r for r, _ in settings}):
            params = {k: p.detach().requires_grad_() for k, p in model.named_parameters()}
            done = 0
            for steps in sorted(s for r, s in settings if r == rate):
                params = adapt(model, params, sx, sy, steps - done, rate, create_graph=False)
                params = {k: p.detach().requires_grad_() for k, p in params.items()}
                done = steps
                with torch.no_grad():
                    result[rate, steps] = (functional_call(model, params, (qx,)) - qy).abs().mean().item()
        return result
    return errors


def with_kriging(guess, settings):
    """Kriging of what is left after `guess`, which gives values for support and query."""
    def errors(design, support, query):
        (sx, sy), (qx, qy) = design.windows(support), design.windows(query)
        support, query, labels, truth = (t.cpu() for t in (support, query, sy, qy))
        result, guesses = {}, {}
        for setting in settings:
            extra = setting[2:]
            if extra not in guesses:
                guesses[extra] = [g.cpu() for g in guess(sx, sy, qx, setting)]
            at_support, at_query = guesses[extra]
            rest = kriging(support, query, labels - at_support, *setting[:2])
            result[setting] = (at_query + rest - truth).abs().mean().item()
        return result
    return errors


def constant(design, support, query):
    return {(): (design.drop[support[:, 0], support[:, 1]].median()
                 - design.drop[query[:, 0], query[:, 1]]).abs().mean().item()}


def network_guess(model):
    def guess(sx, sy, qx, setting):
        with torch.no_grad():
            return model(sx), model(qx)
    return guess


def zero(sx, sy, qx, setting):
    return torch.zeros(len(sx)), torch.zeros(len(qx))


def methods_without_training():
    return {
        "constant": lambda s: constant,
        "kriging": lambda s: with_kriging(zero, s or KRIGING),
        "ridge and kriging": lambda s: with_kriging(
            lambda sx, sy, qx, setting: ridge(sx, sy, qx, setting[2]),
            s or [k + (r,) for k in KRIGING for r in RIDGE]),
    }


def methods_of(model):
    return {
        "not adapted": lambda s: fine_tune(model, [(RATES[0], 0)]),
        "fine-tuned": lambda s: fine_tune(model, s or list(itertools.product(RATES, STEPS))),
        "with kriging": lambda s: with_kriging(network_guess(model), s or KRIGING),
    }


def run(errors, designs, labels, repeats, seed) -> dict:
    """setting -> chip -> error in mV, averaged over the draws and grids of the chip."""
    collected = {}
    for name, design, support, query in draws(designs, labels, repeats, seed):
        for setting, error in errors(design, support, query).items():
            error = error * design.scale if math.isfinite(error) else math.inf
            collected.setdefault(setting, {}).setdefault(data.chip(name), []).append(error)
    return {s: {c: sum(v) / len(v) for c, v in chips.items()} for s, chips in collected.items()}


def mean(chips: dict) -> float:
    return sum(chips.values()) / len(chips)


def on_edge(setting, settings) -> bool:
    """The best value may lie outside of the grid."""
    return any(len(set(column)) > 2 and value in (min(column), max(column))
               for value, column in zip(setting, zip(*settings)))


def evaluate(methods, validation, test, repeats, log=print) -> dict:
    """Choose the setting of each method on validation, then use it once on the test chips."""
    rows = {}
    for labels in LABELS:
        rows[labels] = {}
        for name, method in methods.items():
            tuned = run(method(None), validation, labels, repeats, seed=99)
            best = min(tuned, key=lambda s: mean(tuned[s]))
            row = {"setting": best, "edge": on_edge(best, list(tuned)), "validation": mean(tuned[best])}
            text = f"{labels:4d} labels, {name:18s} validation {row['validation']:.3f} mV {best}"
            if test:
                row["chips"] = next(iter(run(method([best]), test, labels, repeats, seed=7).values()))
                row["test"] = mean(row["chips"])
                text += f", test {row['test']:.3f} mV"
            rows[labels][name] = row
            log(text)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="folder written by irdrop.data")
    parser.add_argument("models", nargs="*", help=".pt files. Without one, only the methods without training")
    parser.add_argument("--untrained", action="store_true", help="random weights: training on the few labels only")
    parser.add_argument("--test", action="store_true", help="also use the test chips")
    parser.add_argument("--repeats", type=int, default=5, help="draws of the known positions for each design")
    parser.add_argument("--spacing", type=int, default=5, help="tile size for the methods without a model file")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                        "cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    names = data.split(data.available(args.data))
    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for path in args.models:
        with open(path[:-3] + ".json") as f:
            settings = json.load(f)
        model = PowerNet(data.CHANNELS)
        model.load_state_dict(torch.load(path, weights_only=True))
        jobs.append((os.path.basename(path)[:-3], settings, methods_of(model.to(args.device))))
    if args.untrained:
        torch.manual_seed(0)
        model = PowerNet(data.CHANNELS).to(args.device)
        jobs.append(("untrained", {"spacing": args.spacing}, {"fine-tuned": methods_of(model)["fine-tuned"]}))
    if not jobs:
        jobs.append(("no-training", {"spacing": args.spacing}, methods_without_training()))
    for name, settings, methods in jobs:
        print(name, flush=True)
        parts = [data.load(args.data, names[p], settings["spacing"], args.device)
                 for p in (("validation", "test") if args.test else ("validation",))]
        rows = evaluate(methods, parts[0], parts[1] if args.test else None, args.repeats,
                        lambda text: print(text, flush=True))
        with open(f"{args.out}/{name}{'' if args.test else '.validation'}.json", "w") as f:
            json.dump({"model": settings, "labels": rows}, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
