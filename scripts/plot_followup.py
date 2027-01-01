"""Draw the gain of every new training start in the follow-up tests of docs/outside_repair/README.md.

Reads the totals in docs/outside_repair/ (no model, X-ray or GPU needed) and writes
docs/outside_repair/followup_chart.png.

Usage:
    python scripts/plot_followup.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "outside_repair"
OUTPUT = RESULTS / "followup_chart.png"

BLUE, GREY, TEXT, MUTED, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
# label, comparison, folder, what picks the row, passed the rule written before the test
ROWS = [
    ("About 3,900 local X-rays", "chest X-ray start against photo start", "limit",
     {"change": "chest_start", "comparison": "main: all images"}, True),
    ("About 3,900 local X-rays", "larger images against normal size", "limit",
     {"change": "large_images", "comparison": "main: all images"}, True),
    ("No local X-rays", "chest X-ray start against photo start", "start", {"comparison": "main"}, False),
    ("100 local X-rays", "chest X-ray start against Guangzhou start", "few_labels",
     {"comparison": "main: chest - guangzhou", "local_images": 100}, True),
    ("500 local X-rays", "chest X-ray start against Guangzhou start", "few_labels",
     {"comparison": "main: chest - guangzhou", "local_images": 500}, False),
    ("100 local X-rays, repeated on other images", "chest X-ray start against Guangzhou start", "repeat",
     {"role": "main"}, False),
]  # fmt: skip


def find(folder, wanted):
    """The one saved comparison that has all the wanted values."""
    table = pd.read_csv(RESULTS / folder / "comparisons.csv")
    for column, value in wanted.items():
        table = table[table[column] == value]
    return table.squeeze()


def main(output=OUTPUT):
    fig, ax = plt.subplots(figsize=(10, 6.4), facecolor="white")
    for row, (label, detail, folder, wanted, passed) in enumerate(ROWS):
        result, color = find(folder, wanted), BLUE if passed else GREY
        ax.hlines(-row, result["ci_low"], result["ci_high"], color=color, linewidth=3)
        ax.plot(result["value"], -row, "o", markersize=12, color=color, markeredgecolor="white")
        ax.text(-0.075, -row + 0.15, label, ha="right", va="center", fontsize=12, color=TEXT)
        ax.text(-0.075, -row - 0.19, detail, ha="right", va="center", fontsize=10.5, color=MUTED)
        ax.text(0.073, -row, f"{result['value']:+.3f}", va="center", fontsize=12, color=TEXT)

    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_xlim(-0.07, 0.07)
    ax.set_ylim(-len(ROWS) + 0.4, 0.6)
    ax.set_yticks([])
    ax.set_xticks([-0.06, -0.03, 0, 0.03, 0.06])
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=11)
    ax.set_xlabel("Change in AUROC (0 = no change, right = better)", fontsize=11, color=MUTED)
    ax.spines[:].set_visible(False)

    title = "A chest X-ray start helps only together with local X-rays"
    fig.text(0.03, 0.94, title, fontsize=17, color=TEXT)
    small = {"fontsize": 11, "color": MUTED}
    fig.text(0.03, 0.89, "Blue: passes the rule written before the test. Grey: does not.", **small)
    note = "Dot: mean of the runs. Line: 97.5% interval (95% for no local X-rays and for the repeat)."
    fig.text(0.03, 0.03, note, **small)
    fig.subplots_adjust(left=0.40, right=0.90, top=0.85, bottom=0.17)
    fig.savefig(output, dpi=200, facecolor="white")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
