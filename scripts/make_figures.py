"""Draw the README and demo figures from the committed result files.

Reads the summary CSVs in docs/ (no model, dataset or GPU needed) and writes, in a light and a dark
version, docs/assets/evidence_*.svg (what the score needs) and transfer_*.svg (the outside hospital).

Usage:
    python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
THEMES = {
    "light": {
        "bg": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "mark": "#257de0",
        "mark2": "#f47230",
    },
    "dark": {
        "bg": "#0B0D0F",
        "text": "#E7E9EC",
        "muted": "#9AA1AD",
        "grid": "#262B32",
        "mark": "#338ced",
        "mark2": "#e76624",
    },
}
X_MIN = 0.93


def load_groups(docs: Path) -> list[tuple[str, list[tuple[str, float]]]]:
    """[(group title, [(row label, test AUROC)])], every value read from a committed CSV."""
    probe = pd.read_csv(docs / "lung_aware_eval" / "lung_aware_summary.csv")
    outline = pd.read_csv(docs / "outline_control" / "outline_control_summary.csv")
    resize = pd.read_csv(docs / "resize_control" / "resize_control_summary.csv")
    files = pd.read_csv(
        docs / "nonanatomical_baseline_patient_disjoint_dedup_rho_v1" / "nonanatomical_baseline_summary.csv"
    ).set_index("features")["test_auroc"]
    shape = pd.read_csv(
        docs / "silhouette_baseline_patient_disjoint_dedup_rho_v1" / "silhouette_baseline_summary.csv"
    )

    def cell(table: pd.DataFrame, group: str, condition: str) -> float:
        row = table[(table["group"] == group) & (table["condition"] == condition)]
        return float(row["auroc_mean"].iloc[0])

    lung_shape = shape[(shape["dilation_px"] == 0) & (shape["features"] == "thumbnail_16x16")]
    trained = [
        ("Whole X-ray", cell(outline, "baseline", "original")),
        ("Lungs only", cell(outline, "thorax_only", "thorax_only")),
        ("Same centre box", cell(outline, "fixed_box", "fixed_box")),
    ]
    for mode, label in (
        ("pad", "Whole X-ray, not stretched"),
        ("center_crop", "Centre square, not stretched"),
    ):
        values = resize.loc[resize["mode"] == mode, "auroc"]
        if len(values):
            trained.append((label, float(values.mean())))
    return [
        ("Trained and tested on", trained),
        (
            "Trained on whole X-rays, then shown only",
            [
                ("The lungs", cell(probe, "baseline", "thorax_only")),
                ("Everything except the lungs", cell(probe, "baseline", "outside_thorax_only")),
                ("The outer 10% frame", cell(probe, "baseline", "margin_only_10")),
            ],
        ),
        (
            "Without seeing any lung tissue",
            [
                ("File size of the image", float(files["file_size_only"])),
                ("Outline of the lungs", float(lung_shape["test_auroc"].iloc[0])),
            ],
        ),
    ]


def draw(groups, theme: dict, path: Path) -> None:
    n_lines = sum(len(rows) + 1.5 for _, rows in groups)
    fig, ax = plt.subplots(figsize=(9, 0.36 * n_lines + 1.5), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    y = 0.0
    for title, rows in groups:
        ax.text(
            -0.56,
            y,
            title,
            transform=ax.get_yaxis_transform(),
            color=theme["muted"],
            fontsize=10.5,
            va="center",
        )
        y -= 1
        for label, value in rows:
            ax.text(
                -0.56,
                y,
                label,
                transform=ax.get_yaxis_transform(),
                color=theme["text"],
                fontsize=12,
                va="center",
            )
            ax.hlines(y, X_MIN, 1.0, color=theme["grid"], linewidth=1, zorder=1)
            ax.plot(value, y, "o", markersize=10, color=theme["mark"], zorder=3)
            ax.text(
                1.03,
                y,
                f"{value:.3f}",
                transform=ax.get_yaxis_transform(),
                color=theme["text"],
                fontsize=12,
                va="center",
            )
            y -= 1
        y -= 0.5
    ax.set_xlim(X_MIN, 1.0)
    ax.set_ylim(y + 0.7, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0.93, 0.95, 0.97, 0.99, 1.0])
    ax.tick_params(axis="x", colors=theme["muted"], length=0, labelsize=10)
    ax.set_xlabel("Test AUROC (1.0 is perfect; axis starts at 0.93)", color=theme["muted"], fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.36, right=0.90, top=0.985, bottom=1.0 / fig.get_figheight() * 0.75)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=theme["bg"], metadata={"Date": None})
    plt.close(fig)


def draw_transfer(table: pd.DataFrame, theme: dict, path: Path) -> None:
    """Own-dataset AUROC against the outside hospital, with each training run shown outside."""
    labels = {
        "baseline": "Whole X-ray",
        "thorax_only": "Lungs only",
        "fixed_box": "Same centre box",
        "random_background": "Lungs only, half the time",
    }
    fig, ax = plt.subplots(figsize=(9, 3.5), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    for row, (group, label) in enumerate(labels.items()):
        part = table[table["group"] == group]
        inside = part.loc[part["target"] == "internal", "auroc"].mean()
        outside = part.loc[part["target"] == "primary", "auroc"]
        y = -row
        ax.text(
            -0.44, y, label, transform=ax.get_yaxis_transform(), color=theme["text"], fontsize=12, va="center"
        )
        ax.hlines(y, outside.mean(), inside, color=theme["grid"], linewidth=2, zorder=1)
        ax.plot(outside, [y] * len(outside), "|", markersize=13, color=theme["mark2"], zorder=2)
        for value, color, name in (
            (inside, "mark", "Own dataset"),
            (outside.mean(), "mark2", "Outside hospital"),
        ):
            ax.plot(value, y, "o", markersize=11, color=theme[color], markeredgecolor=theme["bg"],
                    markeredgewidth=1.5, zorder=3, clip_on=False,
                    label=name if row == 0 else None)  # fmt: skip
            ax.annotate(f"{value:.3f}", (value, y), (0, 11), textcoords="offset points", ha="center",
                        color=theme["text"], fontsize=11)  # fmt: skip
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-3.6, 0.7)
    ax.set_yticks([])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="x", colors=theme["muted"], length=0, labelsize=10)
    ax.set_xlabel("Test AUROC (0.5 is guessing, 1.0 is perfect)", color=theme["muted"], fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, fontsize=11)
    for text in legend.get_texts():
        text.set_color(theme["text"])
    fig.subplots_adjust(left=0.33, right=0.95, top=0.89, bottom=0.17)
    fig.savefig(path, facecolor=theme["bg"], metadata={"Date": None})
    plt.close(fig)


def main():
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "figures"})
    groups = load_groups(ROOT / "docs")
    outside = pd.read_csv(ROOT / "docs" / "external_test" / "test" / "per_model.csv")
    for name, theme in THEMES.items():
        path = ROOT / "docs" / "assets" / f"evidence_{name}.svg"
        draw(groups, theme, path)
        draw_transfer(outside, theme, path.with_name(f"transfer_{name}.svg"))
        print(f"wrote {path.relative_to(ROOT)} and transfer_{name}.svg")


if __name__ == "__main__":
    main()
