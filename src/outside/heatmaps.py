"""Part 3 of docs/outside_repair/PLAN.md: do the heatmaps move towards the radiologists' boxes?

Runs once, after final_test.py. Saves totals only; no image and no per-image row is written.

Usage:
    python src/outside/heatmaps.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast
from src.outside.common import (
    BUDGETS,
    RESULTS,
    SEEDS,
    SIZE,
    STARTS,
    baseline_checkpoint,
    changed_images,
    device,
    load_model,
    outside_table,
    repaired_checkpoint,
)

SOURCE = Path("data/external/vindr-pcxr/vindr-pcxr-1.0.0")
# Findings inside the lungs that can belong to pneumonia, in the dataset's own spelling.
FINDINGS = (
    "Consolidation",
    "Infiltration",
    "Diffuse aveolar opacity",
    "Reticulonodular opacity",
    "Peribronchovascular interstitial opacity",
    "Interstitial lung disease - ILD",
    "Bronchial thickening",
    "Other opacity",
)
METHODS = ("gradcam", "gradient")
SMOOTHING = 5  # pixels


def box_mask(boxes: np.ndarray, width: int, height: int, size: int = SIZE) -> np.ndarray:
    """Union of boxes (x_min, y_min, x_max, y_max in original pixels) on a size x size grid."""
    mask = np.zeros((size, size), dtype=bool)
    for left, top, right, bottom in np.asarray(boxes) / [width, height, width, height] * size:
        rows = slice(max(int(np.floor(top)), 0), max(int(np.ceil(bottom)), 0))
        mask[rows, max(int(np.floor(left)), 0) : max(int(np.ceil(right)), 0)] = True
    return mask


def split_masks(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Positions in `outside_table(split)` of pneumonia images with a usable box, and their masks."""
    import pydicom

    source = "test" if split == "test" else "train"
    boxes = pd.read_csv(SOURCE / f"annotations_{source}.csv")
    boxes = boxes[boxes["class_name"].isin(FINDINGS)].dropna(subset=["x_min"])
    boxes = {name: rows[["x_min", "y_min", "x_max", "y_max"]] for name, rows in boxes.groupby("image_id")}
    table = outside_table(split)
    positions, masks = [], []
    for position in np.flatnonzero(table["primary"] > 0.5):
        name = Path(table["Image Index"][position]).stem
        if name not in boxes:
            continue
        header = pydicom.dcmread(SOURCE / source / f"{name}.dicom", stop_before_pixels=True)
        mask = box_mask(boxes[name].to_numpy(), header.Columns, header.Rows)
        if mask.any() and not mask.all():
            positions.append(position)
            masks.append(mask)
    return np.array(positions), np.array(masks)


def heatmaps(model, images: np.ndarray, method: str) -> np.ndarray:
    """One map per uint8 image for the pneumonia output, higher = more important."""
    target = device()
    model.to(target).eval()
    explainer = (
        GradCAM(model=model, target_layers=[model.get_target_layer()]) if method == "gradcam" else None
    )
    out = []
    for start in range(0, len(images), 32):
        batch = torch.from_numpy(images[start : start + 32]).to(target).float() / 255
        batch = ((batch - 0.5) / 0.25)[:, None].repeat(1, 3, 1, 1)
        if explainer:
            maps = explainer(input_tensor=batch, targets=[ClassifierOutputTarget(0)] * len(batch))
        else:
            batch.requires_grad_(True)
            slopes = torch.autograd.grad(model(batch).sum(), batch)[0]
            maps = slopes.abs().sum(dim=1).cpu().numpy()
            maps = np.stack([gaussian_filter(m, SMOOTHING) for m in maps])
        out.append(maps)
    if explainer:
        explainer.activations_and_grads.release()
    return np.concatenate(out)


def agreement(maps: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Per image: chance that a pixel inside the boxes is hotter than one outside (0.5 = chance level)."""
    return np.array([auroc_fast(mask.reshape(-1), m.reshape(-1)) for m, mask in zip(maps, masks)])


def peak_inside(maps: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Per image: is the hottest pixel inside a box? An empty map counts as a miss."""
    peaks = maps.reshape(len(maps), -1).argmax(axis=1)
    hit = masks.reshape(len(masks), -1)[np.arange(len(masks)), peaks]
    return hit & (maps.reshape(len(maps), -1).max(axis=1) > 0)


def compare(first: np.ndarray, second: np.ndarray, samples: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean of first - second, both [runs, images], with a 95% interval over images."""
    by_run = (first - second).mean(axis=1)
    by_image = (first - second).mean(axis=0)
    index = np.random.default_rng(seed).integers(len(by_image), size=(samples, len(by_image)))
    low, high = np.percentile(by_image[index].mean(axis=1), [2.5, 97.5])
    return {
        "difference": float(by_image.mean()), "ci_low": float(low), "ci_high": float(high),
        "min_run": float(by_run.min()), "max_run": float(by_run.max()),
    }  # fmt: skip


def main():
    out = RESULTS / "heatmaps"
    if (out / "summary.csv").exists():
        raise SystemExit("The heatmap test has already been run. The plan allows it only once.")
    if not (RESULTS / "final" / "per_model.csv").exists():
        raise SystemExit("Run final_test.py first.")

    models = {("guangzhou", "0"): [baseline_checkpoint(seed) for seed in SEEDS]}
    for budget, runs in BUDGETS.items():
        for start in STARTS:
            models[start, budget] = [repaired_checkpoint(start, budget, run) for run in range(runs)]
    average_box = split_masks("pool")[1].mean(axis=0)

    rows, comparisons = [], []
    for split in ("holdout", "test"):
        positions, masks = split_masks(split)
        images = changed_images(split, ["original"])["original"][positions]
        guess = np.repeat(average_box[None], len(masks), axis=0)
        guess_agreement = agreement(guess, masks)
        rows.append(
            {"split": split, "start": "average box", "local_images": "-", "method": "-", "images": len(masks),
             "agreement": guess_agreement.mean(), "sd_over_runs": np.nan,
             "peak_inside": peak_inside(guess, masks).mean(), "empty_maps": 0.0}
        )  # fmt: skip
        for method in METHODS:
            scores = {}
            for (start, budget), paths in models.items():
                print(f"{split}, {method}: {start} start, {budget} images", flush=True)
                maps = [heatmaps(load_model(path), images, method) for path in paths]
                scores[start, budget] = np.stack([agreement(m, masks) for m in maps])
                rows.append(
                    {"split": split, "start": start, "local_images": budget, "method": method,
                     "images": len(masks), "agreement": scores[start, budget].mean(),
                     "sd_over_runs": scores[start, budget].mean(axis=1).std(ddof=1),
                     "peak_inside": np.mean([peak_inside(m, masks).mean() for m in maps]),
                     "empty_maps": np.mean([(m.max(axis=(1, 2)) <= 0).mean() for m in maps])}
                )  # fmt: skip
            for (start, budget), values in scores.items():
                pairs = [("average box", np.repeat(guess_agreement[None], len(values), axis=0))]
                if budget != "0":
                    # Run r started from Guangzhou model r % 3, so it is compared with that model.
                    before = scores["guangzhou", "0"][np.arange(len(values)) % len(SEEDS)]
                    pairs.append(("before retraining", before))
                for name, other in pairs:
                    comparisons.append(
                        {"split": split, "method": method, "start": start, "local_images": budget,
                         "compared_with": name, **compare(values, other)}
                    )  # fmt: skip

    out.mkdir(parents=True, exist_ok=True)
    summary, compared = pd.DataFrame(rows).round(4), pd.DataFrame(comparisons).round(4)
    compared.to_csv(out / "comparisons.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False), compared.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
