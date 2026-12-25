"""Tables of the README from the files that irdrop.evaluate wrote with --test."""

import glob
import json
import sys

LABELS = ("5", "10", "20", "50", "100", "200")
ROWS = (
    ("Median of the known positions", "no-training", "constant"),
    ("Kriging", "no-training", "kriging"),
    ("Regression and kriging", "no-training", "ridge and kriging"),
    ("Network trained on the known positions only", "untrained", "fine-tuned"),
    ("Joint training, fine-tuned", "joint-3000-*", "fine-tuned"),
    ("Longer joint training, fine-tuned", "joint-24000-*", "fine-tuned"),
    ("MAML, fine-tuned", "maml-3000-*", "fine-tuned"),
    ("Joint training and kriging", "joint-3000-*", "with kriging"),
    ("Longer joint training and kriging", "joint-24000-*", "with kriging"),
    ("MAML and kriging", "maml-3000-*", "with kriging"),
)


def by_chip(folder: str, models: str, method: str) -> dict:
    """labels -> chip -> error in mV, the mean of all seeds."""
    runs = []
    for path in sorted(glob.glob(f"{folder}/{models}.json")):
        with open(path) as f:
            runs.append(json.load(f)["labels"])
    if not runs:
        raise SystemExit(f"no {models}.json in {folder}")
    return {k: {c: sum(r[k][method]["chips"][c] for r in runs) / len(runs) for c in sorted(runs[0][k][method]["chips"])}
            for k in LABELS}


def mean(chips: dict) -> float:
    return sum(chips.values()) / len(chips)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "results"
    print("| Known positions | 0 | " + " | ".join(LABELS) + " |\n|---|---|" + "---|" * len(LABELS))
    for title, models, method in ROWS:
        errors = by_chip(folder, models, method)
        other_chips = method == "fine-tuned" and models != "untrained"
        without = f" {mean(by_chip(folder, models, 'not adapted')['5']):.3f}" if other_chips else ""
        print(f"| {title} |{without} | " + " | ".join(f"{mean(errors[k]):.3f}" for k in LABELS) + " |")
    for method in ("fine-tuned", "with kriging"):
        maml = by_chip(folder, "maml-3000-*", method)
        for models in ("joint-3000-*", "joint-24000-*"):
            joint = by_chip(folder, models, method)
            print(f"\nMAML against {models[:-2]}, {method}: change of the error, chips where MAML is better")
            print(" | ".join(f"{100 * (mean(maml[k]) / mean(joint[k]) - 1):+.1f}%, "
                             f"{sum(maml[k][c] < joint[k][c] for c in maml[k])}/{len(maml[k])}" for k in LABELS))


if __name__ == "__main__":
    main()
