"""Loading, scoring and file locations shared by the outside-hospital cause and repair scripts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import ChestXrayDataset
from src.explain.outline_control_eval import GROUPS, SEEDS  # noqa: F401 (SEEDS is used by the scripts)
from src.explain.shortcut_audit import load_or_compute_masks
from src.models.vision_encoder import ChestXrayVisionModel
from src.outside.image_changes import change, grey_histogram, lung_box

EXTERNAL = Path("data/external/vindr-pcxr-prepared")
MODELS = Path("checkpoints/outside_repair")
RESULTS = Path("docs/outside_repair")
SOURCE = Path("data/processed_patient_disjoint_dedup_rho_v1_0/train.csv")
SIZE = 224
SMALL_RUNS, FULL_RUNS = 9, 3
BUDGETS = {"100": SMALL_RUNS, "500": SMALL_RUNS, "all": FULL_RUNS}
STARTS = ("guangzhou", "imagenet")


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def baseline_checkpoint(seed: int) -> Path:
    return Path(GROUPS["baseline"](seed)) / "best_model.pth"


def repaired_checkpoint(start: str, budget: str, run: int) -> Path:
    return MODELS / f"{start}_{budget}_r{run}.pth"


def load_model(path: Path) -> ChestXrayVisionModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ChestXrayVisionModel(num_classes=1, pretrained=False, use_cbam=checkpoint["use_cbam"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def score(model, images: np.ndarray) -> np.ndarray:
    """Logits for uint8 images [n, size, size], normalised as in ChestXrayDataset."""
    target = device()
    model.to(target).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), 64):
            batch = torch.from_numpy(images[start : start + 64]).to(target).float() / 255
            batch = ((batch - 0.5) / 0.25)[:, None].expand(-1, 3, -1, -1)
            out.append(model(batch).reshape(-1).float().cpu().numpy())
    return np.concatenate(out)


def outside_table(split: str) -> pd.DataFrame:
    table = pd.read_csv(EXTERNAL / f"{split}.csv")
    return table.dropna(subset=["primary"]).reset_index(drop=True)


def lung_boxes(split: str) -> dict[str, np.ndarray | None]:
    """Lung box per image name; masks are cached next to the images."""
    dataset = ChestXrayDataset(str(EXTERNAL / f"{split}.csv"), str(EXTERNAL / "images"), ["versus_all"], [])
    masks = load_or_compute_masks(
        EXTERNAL / f"lung_masks_{split}.npz", dataset, len(dataset), SIZE, 0.3, False
    )
    return {name: lung_box(mask) for name, mask in zip(dataset.df["Image Index"], masks)}


def guangzhou_reference() -> tuple[np.ndarray, np.ndarray]:
    """Median lung box and mean grey histogram of the Guangzhou training images (computed once)."""
    cache = EXTERNAL / "guangzhou_reference.json"
    if not cache.exists():
        dataset = ChestXrayDataset(str(SOURCE), "data/raw/images", ["Pneumonia"], [])
        masks = load_or_compute_masks(
            Path("data/lung_masks/train.npz"), dataset, len(dataset), SIZE, 0.3, False
        )
        boxes = [box for box in map(lung_box, masks) if box is not None]
        histogram = np.zeros(256)
        for name in dataset.df["Image Index"]:
            with Image.open(dataset.image_dir / name) as image:
                histogram += grey_histogram(np.asarray(image.convert("L").resize((SIZE, SIZE))))
        record = {"box": np.median(boxes, axis=0).tolist(), "histogram": (histogram / len(dataset)).tolist()}
        cache.write_text(json.dumps(record), encoding="utf-8")
    record = json.loads(cache.read_text(encoding="utf-8"))
    return np.array(record["box"]), np.array(record["histogram"])


def changed_images(split: str, conditions) -> dict[str, np.ndarray]:
    """uint8 arrays [n, size, size] per condition for the images of `outside_table(split)`."""
    boxes, (box, histogram) = lung_boxes(split), guangzhou_reference()
    names = outside_table(split)["Image Index"]
    out = {c: np.empty((len(names), SIZE, SIZE), dtype=np.uint8) for c in conditions}
    for i, name in enumerate(names):
        with Image.open(EXTERNAL / "images" / name) as image:
            grey = image.convert("L")
        for condition in conditions:
            out[condition][i] = change(grey, condition, boxes[name], box, histogram, SIZE)
        if (i + 1) % 500 == 0 or i + 1 == len(names):
            print(f"  images: {i + 1}/{len(names)}", flush=True)
    return out
