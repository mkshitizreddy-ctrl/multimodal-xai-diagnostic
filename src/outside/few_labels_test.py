"""Does the chest X-ray start help with few local labels? Rules: docs/outside_repair/PLAN_6_FEW_LABELS.md.

Trains 18 models on 100 or 500 pool images and compares them with the 36 models of repair.py.
Finished models are skipped, so training can be stopped and restarted. Saves totals only.

Usage:
    python src/outside/few_labels_test.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast
from src.outside.common import (
    MODELS,
    RESULTS,
    SEEDS,
    SMALL_RUNS,
    baseline_checkpoint,
    changed_images,
    load_model,
    outside_table,
    repaired_checkpoint,
    score,
)
from src.outside.limit_test import adapt_first_layer, chest_features, fit, new_model
from src.outside.local_age_test import look_alikes
from src.outside.repair import draw
from src.seeding import set_seed

SIZES = ("100", "500")
OLD_STARTS = ("guangzhou", "imagenet")
SMALL_EFFECT, RUNS_NEEDED = 0.02, 8


def checkpoint(start: str, size: str, run: int) -> Path:
    if start in OLD_STARTS:
        return repaired_checkpoint(start, size, run)
    return MODELS.with_name("few_labels_test") / f"{start}_{size}_r{run}.pth"


def unseen_images(labels: np.ndarray, pairs, run: int) -> np.ndarray:
    """Images used by no model of this run, and not looking almost the same as a used one."""
    used = np.zeros(len(labels), dtype=bool)
    for size in SIZES:
        used[draw(labels, size, run)] = True
    unseen = ~used
    for first, second in pairs:
        if used[first] or used[second]:
            unseen[[first, second]] = False
    return unseen


def train_missing(images: np.ndarray, labels: np.ndarray, chest: dict) -> None:
    jobs = [(size, run) for size in SIZES for run in range(SMALL_RUNS)]
    for number, (size, run) in enumerate(jobs, start=1):
        path = checkpoint("chest", size, run)
        print(f"[{number}/{len(jobs)}] chest X-ray start, {size} images, run {run}", flush=True)
        if path.exists():
            print("    done, skipped", flush=True)
            continue
        began, chosen = time.time(), draw(labels, size, run)
        set_seed(run)
        model = fit(new_model("chest_start", chest), images[chosen], labels[chosen], run, mixed=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        torch.save({"model_state_dict": model.state_dict(), "use_cbam": True}, partial)
        partial.replace(path)
        print(f"    finished in {(time.time() - began) / 60:.1f} minutes", flush=True)


# --- comparisons --------------------------------------------------------------------------------


def paired_gain(labels, unseen, new, old, level: float, samples: int = 2000, seed: int = 0) -> dict:
    """AUROC of `new` minus `old`, all [runs, images]; draws images within class and also the runs."""
    classes, rng = [np.flatnonzero(labels), np.flatnonzero(~labels)], np.random.default_rng(seed)

    def gains(index):
        kept = [index[u[index]] for u in unseen]
        return np.array(
            [auroc_fast(labels[i], n[i]) - auroc_fast(labels[i], o[i]) for i, n, o in zip(kept, new, old)]
        )

    observed = gains(np.arange(len(labels)))
    draws = [
        rng.choice(gains(np.concatenate([rng.choice(c, len(c)) for c in classes])), len(observed)).mean()
        for _ in range(samples)
    ]
    low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
    return {
        "value": float(observed.mean()), "ci_low": float(low), "ci_high": float(high),
        "min_run": float(observed.min()), "max_run": float(observed.max()),
        "runs_improved": int((observed > 0).sum()), "runs_worse": int((observed < 0).sum()),
        "interval_percent": level,
    }  # fmt: skip


def verdict(result: dict) -> str:
    """The table of the plan."""
    small = result["ci_high"] < SMALL_EFFECT
    if result["ci_low"] > 0 and result["runs_improved"] >= RUNS_NEEDED:
        return "better, but small" if small else "better"
    if result["ci_high"] < 0 and result["runs_worse"] >= RUNS_NEEDED:
        return "worse"
    return "no useful gain" if small else "unclear"


def analyse(labels: np.ndarray, unseen: np.ndarray, scores: dict, samples: int = 2000):
    """Every number of the plan; `scores` holds [runs, images] per (start, size)."""
    rows = [
        {"comparison": title, "local_images": size,
         **paired_gain(labels, unseen, scores["chest", size], scores[old, size], level, samples)}
        for title, old, level in (
            ("main: chest - guangzhou", "guangzhou", 97.5), ("extra: chest - imagenet", "imagenet", 99),
        )
        for size in SIZES
    ]  # fmt: skip
    totals = []
    for (start, size), values in scores.items():
        aurocs = [auroc_fast(labels[u], s[u]) for u, s in zip(unseen, values)]
        totals.append(
            {
                "start": start, "local_images": size, "auroc_mean": np.mean(aurocs),
                "auroc_std": np.std(aurocs, ddof=1), "auroc_min": min(aurocs), "auroc_max": max(aurocs),
            }
        )  # fmt: skip
    answers = {row["local_images"]: verdict(row) for row in rows if row["comparison"].startswith("main")}
    return pd.DataFrame(rows), pd.DataFrame(totals), answers


def main():
    out = RESULTS / "few_labels"
    if (out / "comparisons.csv").exists():
        raise SystemExit("The few labels test has already been run. Its results are computed only once.")
    runs = range(SMALL_RUNS)
    needed = [checkpoint(start, size, run) for start in OLD_STARTS for size in SIZES for run in runs]
    if not all(path.exists() for path in [*needed, *map(baseline_checkpoint, SEEDS)]):
        raise SystemExit("Some of the earlier models are missing. Nothing was trained.")
    chest = adapt_first_layer(chest_features())
    print("Preparing the images and looking for look-alikes", flush=True)
    table = outside_table("pool")
    labels = table["primary"].to_numpy() > 0.5
    images = changed_images("pool", ["original"])["original"]
    pairs = look_alikes(table["Image Index"])
    unseen = np.stack([unseen_images(labels, pairs, run) for run in runs])

    train_missing(images, labels, chest)

    print("Scoring", flush=True)
    before = [score(load_model(baseline_checkpoint(seed)), images) for seed in SEEDS]
    scores = {("guangzhou", "0"): np.stack([before[run % len(SEEDS)] for run in runs])}
    for start in ("chest", *OLD_STARTS):
        for size in SIZES:
            scores[start, size] = np.stack(
                [score(load_model(checkpoint(start, size, run)), images) for run in runs]
            )
    print("Computing the intervals (a few minutes)", flush=True)
    compared, totals, answers = analyse(labels, unseen, scores)

    out.mkdir(parents=True, exist_ok=True)
    totals.round(4).to_csv(out / "totals.csv", index=False)
    answers["images_scored_per_run"] = [int(unseen.sum(1).min()), int(unseen.sum(1).max())]
    (out / "verdict.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    print(totals.round(3).to_string(index=False), compared.round(3).to_string(index=False), sep="\n\n")
    for size in SIZES:
        print(f"\nVERDICT BY THE WRITTEN RULE, {size} IMAGES: {answers[size]}")


if __name__ == "__main__":
    main()
