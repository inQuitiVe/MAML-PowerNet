"""Draws docs/results.svg from the files in results/. Needs matplotlib."""

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

from irdrop.summary import LABELS, by_chip, mean

INK, GRAY, GRID = "#191919", "#666666", "#e4e4e4"
matplotlib.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.hashsalt": "irdrop",
                            "text.color": INK, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY})
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="white", width_ratios=(1.25, 1))
places = range(len(LABELS))

for title, models, method, color in (
        ("Kriging", "no-training", "kriging", "#257de0"),
        ("Regression and kriging", "no-training", "ridge and kriging", "#f47230"),
        ("MAML and kriging", "maml-3000-*", "with kriging", "#00b894")):
    values = [mean(chips) for chips in by_chip("results", models, method).values()]
    left.plot(places, values, color=color, lw=2, marker="o", ms=6, mec="white", mew=1, label=title)
    if values[0] > 0.3:         # the lowest line starts at the dashed one, which has its own label
        left.annotate(f"{values[0]:.2f}", (0, values[0]), (-6, 0), textcoords="offset points", ha="right", va="center")
without = mean(by_chip("results", "joint-24000-*", "not adapted")["5"])
left.axhline(without, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=0)
left.annotate(f"{without:.2f}: network without\nany known position", (5.2, without), (0, 5),
              textcoords="offset points", ha="right", fontsize=9, color=GRAY)
left.set(ylim=(0, 0.6), xlim=(-0.6, 5.2), ylabel="Mean absolute error (mV)")
left.set_title("The network helps most with few known positions", loc="left", fontsize=11, color=INK)
left.legend(frameon=False, loc="upper right")

right.axhline(0, color=GRAY, lw=1)
for title, models, method, color, shift in (
        ("All weights adapted", "joint-24000-*", "fine-tuned", "#257de0", -0.17),
        ("Corrected by kriging", "joint-3000-*", "with kriging", "#f47230", 0.17)):
    maml, joint = by_chip("results", "maml-3000-*", method), by_chip("results", models, method)
    for x, k in zip(places, LABELS):
        chips = [100 * (maml[k][c] / joint[k][c] - 1) for c in maml[k]]
        right.plot([x + shift] * len(chips), chips, "o", color=color, alpha=0.45, ms=6, mec="white", mew=0.8)
    right.plot([x + shift for x in places], [100 * (mean(maml[k]) / mean(joint[k]) - 1) for k in LABELS], "_",
               color=color, ms=13, mew=3, label=title)
right.set(ylabel="Error of MAML relative to\njoint training (%), dots: single chips", xlim=(-0.5, 5.5))
right.set_title("MAML lowers the error from 10 positions on", loc="left", fontsize=11, color=INK)
right.legend(frameon=False, loc="upper right")

for axis in (left, right):
    axis.set_xticks(list(places), LABELS)
    axis.set_xlabel("Known positions on the new chip")
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    for side in axis.spines.values():
        side.set_visible(False)
figure.tight_layout(w_pad=3)
figure.savefig("docs/results.svg", metadata={"Date": None})
