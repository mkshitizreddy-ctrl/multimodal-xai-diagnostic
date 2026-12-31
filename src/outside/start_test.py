"""Do Guangzhou models travel better from a chest X-ray start? Rules: docs/outside_repair/PLAN_5_START.md.

Trains nine models on Guangzhou images with src/train.py, then scores them on the Vietnam pool.
Finished models are skipped, so training can be stopped and restarted. Saves totals only.

Usage:
    python src/outside/start_test.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast
from src.outside.common import (
    MODELS,
    RESULTS,
    SEEDS,
    SIZE,
    SOURCE,
    baseline_checkpoint,
    changed_images,
    load_model,
    outside_table,
    score,
)
from src.outside.limit_test import CHEST_WEIGHTS, adapt_first_layer, chest_features

CONFIG = "configs/vision_patient_disjoint_dedup_rho_v1_0.yaml"  # the baseline settings
STARTS = ("imagenet", "chest")
ALL_SEEDS = (*SEEDS, 1, 2, 3)
PLAIN, FIXED = "original", "framing_and_brightness"
HOME = "Guangzhou test set"
SMALL_EFFECT, HOME_LOSS, PAIRS_NEEDED = 0.02, -0.01, 5
FOLDER = MODELS.with_name("start_test")


# --- training -----------------------------------------------------------------------------------


def checkpoint(start: str, seed: int) -> Path:
    if start == "imagenet" and seed in SEEDS:
        return baseline_checkpoint(seed)
    return FOLDER / f"{start}_s{seed}" / "best_model.pth"


def finished(start: str, seed: int) -> bool:
    path = checkpoint(start, seed)
    return path.exists() and path.with_name("run_complete.json").exists()


def train_missing(chest_file: Path) -> None:
    jobs = [(start, seed) for seed in ALL_SEEDS for start in STARTS]
    for number, (start, seed) in enumerate(jobs, start=1):
        print(f"[{number}/{len(jobs)}] {start} start, seed {seed}", flush=True)
        if finished(start, seed):
            print("    done, skipped", flush=True)
            continue
        began, folder = time.time(), checkpoint(start, seed).parent
        command = [
            sys.executable, "src/train.py", "--data-config", "configs/data.yaml", "--train-config", CONFIG,
            "--seed", str(seed), "--checkpoint-dir", str(folder),
            "--log-dir", f"logs/start_test/{folder.name}",
        ]  # fmt: skip
        if start == "chest":
            command += ["--backbone-weights", str(chest_file)]
        subprocess.run(command, check=True)
        minutes = round((time.time() - began) / 60, 1)
        record = {"config": CONFIG, "start": start, "seed": seed, "minutes": minutes}
        (folder / "run_complete.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"    finished in {minutes} minutes", flush=True)


# --- scoring ------------------------------------------------------------------------------------


class ChestModelAlone(nn.Module):
    """The library's model with its own pneumonia output, fed with this project's input."""

    def __init__(self, library: nn.Module):
        super().__init__()
        self.library, self.output = library, list(library.pathologies).index("Pneumonia")

    def forward(self, x):
        return self.library(x[:, :1] * 512)[:, self.output]


def home_test() -> tuple[np.ndarray, np.ndarray]:
    """Labels and grey images of the Guangzhou test set, resized as in training."""
    table = pd.read_csv(SOURCE.with_name("test.csv"))
    images = np.empty((len(table), SIZE, SIZE), dtype=np.uint8)
    for i, name in enumerate(table["Image Index"]):
        with Image.open(Path("data/raw/images") / name) as image:
            images[i] = np.asarray(image.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    return table["Pneumonia"].to_numpy() > 0.5, images


# --- comparisons --------------------------------------------------------------------------------


def paired_gain(labels, new, old, level: float, samples: int = 2000, seed: int = 0) -> dict:
    """AUROC of `new` minus `old`, both [pairs, images]; draws images within class and also the pairs."""
    classes, rng = [np.flatnonzero(labels), np.flatnonzero(~labels)], np.random.default_rng(seed)

    def gains(index):
        y = labels[index]
        return np.array([auroc_fast(y, n[index]) - auroc_fast(y, o[index]) for n, o in zip(new, old)])

    observed = gains(np.arange(len(labels)))
    draws = [
        rng.choice(gains(np.concatenate([rng.choice(c, len(c)) for c in classes])), len(observed)).mean()
        for _ in range(samples)
    ]
    low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
    return {
        "value": float(observed.mean()), "ci_low": float(low), "ci_high": float(high),
        "min_pair": float(observed.min()), "max_pair": float(observed.max()),
        "pairs_improved": int((observed > 0).sum()), "interval_percent": level,
    }  # fmt: skip


def verdict(result: dict) -> str:
    """The table of the plan."""
    small = result["ci_high"] < SMALL_EFFECT
    if result["ci_low"] > 0 and result["pairs_improved"] >= PAIRS_NEEDED:
        return "better, but small" if small else "better"
    return "no useful gain" if small else "unclear"


def analyse(labels: dict, scores: dict, alone: dict, samples: int = 2000):
    """Every number of the plan; keys are the image sets, `scores` holds [seeds, images] per start."""
    rows = [
        {"comparison": title, "images": name,
         **paired_gain(labels[name], scores[name]["chest"], scores[name]["imagenet"], level, samples)}
        for title, name, level in (("main", PLAIN, 95), ("safety at home", HOME, 95), ("extra", FIXED, 99))
    ]  # fmt: skip
    totals = []
    for name, y in labels.items():
        for start in STARTS:
            values = [auroc_fast(y, s) for s in scores[name][start]]
            totals.append((name, f"Guangzhou, {start} start", np.mean(values), np.std(values, ddof=1)))
        totals.append((name, "chest X-ray model alone", auroc_fast(y, alone[name]), np.nan))
    answers = {"main": verdict(rows[0]), "safety_check_at_home_passes": rows[1]["ci_low"] > HOME_LOSS}
    return (
        pd.DataFrame(rows),
        pd.DataFrame(totals, columns=["images", "models", "auroc_mean", "auroc_std"]),
        answers,
    )


def main():
    out = RESULTS / "start"
    if (out / "comparisons.csv").exists():
        raise SystemExit("The start test has already been run. Its results are computed only once.")
    if not all(finished("imagenet", seed) for seed in SEEDS):
        raise SystemExit("The three baseline models are missing. Nothing was trained.")
    FOLDER.mkdir(parents=True, exist_ok=True)
    chest_file = FOLDER / "chest_features.pth"
    torch.save(adapt_first_layer(chest_features()), chest_file)
    train_missing(chest_file)

    print("Preparing the images", flush=True)
    pool = outside_table("pool")["primary"].to_numpy() > 0.5
    images = changed_images("pool", [PLAIN, FIXED])
    home_labels, images[HOME] = home_test()
    labels = {PLAIN: pool, FIXED: pool, HOME: home_labels}

    print("Scoring", flush=True)
    import torchxrayvision as xrv

    library = ChestModelAlone(xrv.models.DenseNet(weights=CHEST_WEIGHTS))
    alone = {name: score(library, images[name]) for name in labels}
    models = {start: [load_model(checkpoint(start, seed)) for seed in ALL_SEEDS] for start in STARTS}
    scores = {
        name: {start: np.stack([score(m, images[name]) for m in models[start]]) for start in STARTS}
        for name in labels
    }
    print("Computing the intervals (a few minutes)", flush=True)
    compared, totals, answers = analyse(labels, scores, alone)

    out.mkdir(parents=True, exist_ok=True)
    totals.round(4).to_csv(out / "totals.csv", index=False)
    (out / "verdict.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    print(totals.round(3).to_string(index=False), compared.round(3).to_string(index=False), sep="\n\n")
    print(f"\nVERDICT BY THE WRITTEN RULE: {answers['main']}")
    print(f"SAFETY CHECK AT HOME: {'passes' if answers['safety_check_at_home_passes'] else 'fails'}")


if __name__ == "__main__":
    main()
