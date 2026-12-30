"""Do models trained in Vietnam do better on babies? Rules: docs/outside_repair/PLAN_3_BABIES.md.

Trains 15 models on the pool, each scored only on images it never saw. Finished models are skipped, so
training can be stopped and restarted. Results are computed once and saved as totals only.

Usage:
    python src/outside/local_age_test.py
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.scripts.audit_dataset import difference_hash, near_duplicate_pairs
from src.outside.common import (
    EXTERNAL,
    MODELS,
    RESULTS,
    SEEDS,
    baseline_checkpoint,
    changed_images,
    load_model,
    score,
)
from src.outside.reader_test import bootstrap, facts, same_group_auroc, strata
from src.outside.repair import step_count, train

RUNS, FOLDS = 3, 5
LOCAL, SOURCE_FIXED = "original", "framing_and_brightness"


def age_groups(age: np.ndarray) -> np.ndarray:
    return np.select([age < 1, (age >= 1) & (age < 6), age >= 6], ["baby", "child", "older"], "unknown")


def look_alikes(names) -> list[tuple[int, int]]:
    def one(name):
        with Image.open(EXTERNAL / "images" / name) as image:
            return difference_hash(image)

    with ThreadPoolExecutor(8) as workers:
        hashes = np.stack(list(workers.map(one, names)))
    return [(i, j) for i, j, _distance in near_duplicate_pairs(hashes, hashes, 8) if i < j]


def divide(keys: np.ndarray, pairs, run: int) -> np.ndarray:
    """Part 0 to 4 of every image, balanced within each key; look-alikes share a part."""
    rng = np.random.default_rng(2000 + run)
    parts = np.empty(len(keys), dtype=int)
    start = 0
    for key in np.unique(keys):
        members = rng.permutation(np.flatnonzero(keys == key))
        parts[members] = (np.arange(len(members)) + start) % FOLDS
        start += len(members)
    # Repeated so that chains (a-b, b-c) also end in one part.
    for _ in pairs:
        for first, second in pairs:
            parts[second] = parts[first] = min(parts[first], parts[second])
    return parts


def train_missing(images, labels, parts) -> None:
    jobs = [(run, fold) for run in range(RUNS) for fold in range(FOLDS)]
    for number, (run, fold) in enumerate(jobs, start=1):
        path = checkpoint(run, fold)
        print(f"[{number}/{len(jobs)}] run {run}, part {fold} kept out", flush=True)
        if path.exists():
            print("    done, skipped", flush=True)
            continue
        began = time.time()
        learn = parts[run] != fold
        print(f"    {learn.sum()} images, {step_count(int(learn.sum()))} steps", flush=True)
        model = train("imagenet", images[learn], labels[learn], 100 * (run + 1) + fold)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        torch.save({"model_state_dict": model.state_dict(), "use_cbam": True}, partial)
        partial.replace(path)
        print(f"    finished in {(time.time() - began) / 60:.1f} minutes", flush=True)


def checkpoint(run: int, fold: int) -> Path:
    return MODELS.with_name("local_age_test") / f"imagenet_run{run}_part{fold}.pth"


# --- comparisons --------------------------------------------------------------------------------


def verdict(more_gain: dict, baby_gain: dict, still_harder: dict) -> str:
    """The table of the plan."""
    a = more_gain["ci_low"] > 0 and more_gain["min_model"] > 0 and baby_gain["ci_low"] > 0
    b = still_harder["ci_low"] > 0 and still_harder["min_model"] > 0
    return {(True, True): "both", (True, False): "lacked babies", (False, True): "babies harder"}.get(
        (a, b), "unclear"
    )


def analyse(labels, readers, ages, parts, local, source):
    """Every number of the plan. `parts`, `local` and `source` are [runs, images]."""
    everyone = np.ones(len(labels), dtype=bool)
    baby, child = ages == "baby", ages == "child"
    same_reader = np.stack([strata(p, readers) for p in parts])
    layers = strata(ages, labels)

    def auroc(index, scores, run, keep=everyone, groups=parts):
        chosen = index[keep[index]]
        return same_group_auroc(labels[chosen], scores[run][chosen], groups[run][chosen])

    def per_run(formula):
        return lambda index: [formula(index, run) for run in range(len(parts))]

    def gain(index, run, keep):
        return auroc(index, local, run, keep) - auroc(index, source, run, keep)

    questions = {
        "A: gain of babies minus gain of 1 to 5 years": (
            95,
            lambda i, r: gain(i, r, baby) - gain(i, r, child),
        ),
        "gain of babies": (95, lambda i, r: gain(i, r, baby)),
        "gain of 1 to 5 years": (95, lambda i, r: gain(i, r, child)),
        "B: 1 to 5 years minus babies, Vietnam models": (
            95,
            lambda i, r: auroc(i, local, r, child) - auroc(i, local, r, baby),
        ),
        "extra: gain over all images": (99, lambda i, r: gain(i, r, everyone)),
        "extra: B in same-radiologist pairs": (
            99,
            lambda i, r: auroc(i, local, r, child, same_reader) - auroc(i, local, r, baby, same_reader),
        ),
        "extra: same radiologist minus all pairs, Vietnam models": (
            99,
            lambda i, r: auroc(i, local, r, everyone, same_reader) - auroc(i, local, r),
        ),
    }
    results = {name: bootstrap(per_run(f), layers, level) for name, (level, f) in questions.items()}
    names = list(questions)
    answer = verdict(results[names[0]], results[names[1]], results[names[3]])

    index = np.arange(len(labels))
    totals = [
        {
            "group": group, "models": models,
            "pneumonia": int(labels[keep].sum()), "no_finding": int((~labels[keep]).sum()),
            "auroc_mean": float(np.mean(values)), "auroc_std": float(np.std(values, ddof=1)),
        }
        for group, keep in {"all": everyone, "under 1 year": baby, "1 to 5 years": child}.items()
        for models, scores in {"Guangzhou, fixed images": source, "Vietnam": local}.items()
        for values in [[auroc(index, scores, run, keep) for run in range(len(parts))]]
    ]  # fmt: skip
    compared = pd.DataFrame([{"comparison": name, **result} for name, result in results.items()])
    return compared, pd.DataFrame(totals), answer


def main():
    out = RESULTS / "babies"
    if (out / "comparisons.csv").exists():
        raise SystemExit("The baby test has already been run. Its results are computed only once.")
    print("Reading radiologists and ages, and looking for look-alike images", flush=True)
    pool, _other = facts()
    labels, readers = pool["primary"].to_numpy() > 0.5, pool["reader"].to_numpy()
    ages = age_groups(pool["age"].to_numpy())
    pairs = look_alikes(pool["Image Index"])
    print(f"{len(pool)} images, {len(pairs)} look-alike pairs kept together", flush=True)
    keys = strata(ages, labels, readers)
    parts = np.stack([divide(keys, pairs, run) for run in range(RUNS)])
    images = changed_images("pool", [LOCAL, SOURCE_FIXED])

    train_missing(images[LOCAL], labels, parts)

    print("Scoring every image with models that never saw it", flush=True)
    local, source = np.empty((RUNS, len(pool))), np.empty((RUNS, len(pool)))
    for run in range(RUNS):
        source[run] = score(load_model(baseline_checkpoint(SEEDS[run])), images[SOURCE_FIXED])
        for fold in range(FOLDS):
            unseen = parts[run] == fold
            local[run, unseen] = score(load_model(checkpoint(run, fold)), images[LOCAL][unseen])
    print("Computing the intervals (a few minutes)", flush=True)
    compared, totals, answer = analyse(labels, readers, ages, parts, local, source)

    out.mkdir(parents=True, exist_ok=True)
    totals.round(4).to_csv(out / "groups.csv", index=False)
    (out / "verdict.json").write_text(json.dumps({"verdict": answer}, indent=2), encoding="utf-8")
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    print(totals.round(3).to_string(index=False), compared.round(3).to_string(index=False), sep="\n\n")
    print(f"\nVERDICT BY THE WRITTEN RULE: {answer}")


if __name__ == "__main__":
    main()
