"""Draw what each image change did to the outside score (part 1 of docs/outside_repair/PLAN.md).

Reads the totals in docs/outside_repair/cause/ (no model, X-ray or GPU needed) and writes
docs/outside_repair/cause_chart.png.

Usage:
    python scripts/plot_cause.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAUSE = ROOT / "docs" / "outside_repair" / "cause"
OUTPUT = ROOT / "docs" / "outside_repair" / "cause_chart.png"

BLUE, GREY, TEXT, MUTED, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
ROWS = [
    ("framing_and_brightness", "Framing and brightness together"),
    ("brightness", "Brightness matched"),
    ("lung_framing", "Lungs moved to the usual place"),
    ("centre_framing", "Control: same-size centre crop"),
    ("jpeg", "Saved as JPEG"),
]


def load_results():
    """The comparisons (one row each) and the AUROC of every model (rows: change, columns: model)."""
    compared = pd.read_csv(CAUSE / "comparisons.csv").set_index("comparison")
    models = pd.read_csv(CAUSE / "per_model.csv").pivot(index="condition", columns="seed", values="auroc")
    return compared, models


def passes_rule(compared, change):
    """PLAN.md rule: interval above zero, all three models better. Framing must also beat its control."""
    names = [f"{change} - original"]
    if change == "lung_framing":
        names.append("lung_framing - centre_framing")
    return all(compared.loc[name, "ci_low"] > 0 and compared.loc[name, "min_seed"] > 0 for name in names)


def main(output=OUTPUT):
    compared, models = load_results()
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor="white")

    for row, (change, label) in enumerate(ROWS):
        y = -row
        result = compared.loc[f"{change} - original"]
        color = BLUE if passes_rule(compared, change) else GREY
        each_model = models.loc[change] - models.loc["original"]

        ax.hlines(y, result["ci_low"], result["ci_high"], color=color, linewidth=3)
        ax.plot(each_model.mean(), y, "o", markersize=12, color=color, markeredgecolor="white")
        ax.plot(each_model, [y - 0.27] * len(each_model), "|", markersize=9, color=MUTED)
        ax.text(-0.025, y, label, ha="right", va="center", fontsize=12, color=TEXT)
        ax.text(0.092, y, f"{each_model.mean():+.3f}", va="center", fontsize=12, color=TEXT)

    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_xlim(-0.02, 0.09)
    ax.set_ylim(-len(ROWS) + 0.4, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=11)
    ax.set_xlabel("Change in AUROC (0 = no change, right = better)", fontsize=11, color=MUTED)
    ax.spines[:].set_visible(False)

    fig.text(0.03, 0.93, "Framing and brightness each explain part of the drop", fontsize=17, color=TEXT)
    small = {"fontsize": 11, "color": MUTED}
    fig.text(0.03, 0.875, "Blue: passes the rule written before the test. Grey: does not.", **small)
    fig.text(0.03, 0.03, "Dot: mean of three models. Line: 99% interval. Small ticks: each model.", **small)
    fig.subplots_adjust(left=0.34, right=0.90, top=0.83, bottom=0.19)
    fig.savefig(output, dpi=200, facecolor="white")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
