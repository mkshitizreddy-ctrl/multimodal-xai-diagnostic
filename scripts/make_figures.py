"""Draw the README and demo figure from the committed result files.

Reads the summary CSVs in docs/ (no model, dataset or GPU needed) and writes
docs/assets/evidence_light.svg and evidence_dark.svg.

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
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6", "mark": "#257de0"},
    "dark": {"bg": "#0B0D0F", "text": "#E7E9EC", "muted": "#9AA1AD", "grid": "#262B32", "mark": "#338ced"},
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


def main():
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "figures"})
    groups = load_groups(ROOT / "docs")
    for name, theme in THEMES.items():
        path = ROOT / "docs" / "assets" / f"evidence_{name}.svg"
        draw(groups, theme, path)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
